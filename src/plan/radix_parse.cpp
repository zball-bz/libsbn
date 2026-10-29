// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer parsing (plan/radix_parse.hpp, docs/design/radix.md section 4).
#include "plan/radix_parse.hpp"
#include "core/word.hpp"
#include <algorithm>
#include <array>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;
using u128 = unsigned __int128;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }
constexpr uint64_t leaf_digits = 128;   // one parse_integer_blocks block

// o^64 and o^128 for odd o in 3..63, at compile time (31 x 18 limbs).
struct seed_powers {
    limb p1[6], p2[12];
};
consteval std::array<seed_powers, 64> make_seeds() {
    std::array<seed_powers, 64> out{};
    for (unsigned o = 3; o < 64; o += 2) {
        limb x[12] = {1};
        size_t n = 1;
        for (unsigned j = 1; j <= 128; ++j) {
            u128 carry = 0;
            for (size_t i = 0; i < n; ++i) {
                const u128 t = u128(x[i]) * o + carry;
                x[i] = limb(t);
                carry = t >> 64;
            }
            if (carry) x[n++] = limb(carry);
            if (j == 64)
                for (size_t i = 0; i < 6; ++i) out[o].p1[i] = x[i];
        }
        for (size_t i = 0; i < 12; ++i) out[o].p2[i] = x[i];
    }
    return out;
}
constexpr auto seeds = make_seeds();

// The tree's sizes, all from the logarithm bounds (deterministic, so the quote is exact).
struct geometry {
    cr::base_info b;
    size_t value(uint64_t digits) const noexcept { return cr::limbs_for_bits(cr::power_bits(b.base_bound, digits)); }
    size_t power(unsigned k) const noexcept { return cr::power_limbs(b, uint64_t(1) << k); }   // P(2^k)
};
// The split of a node of `digits` digits (> leaf_digits): its low 2^k fragments.
unsigned split_of(uint64_t digits) noexcept {
    const uint64_t f = (digits + cr::fragment_digits - 1) / cr::fragment_digits;
    return 63 - unsigned(__builtin_clzll(f - 1));
}

// Frame bytes of a node (docs: execution order low -> H -> high -> z = H P -> add).
uint64_t node_bytes(const geometry &g, uint64_t digits, const mul_rule &rule, const uint64_t *perfect) noexcept {
    if (digits <= leaf_digits) return 0;
    const unsigned k = split_of(digits);
    const uint64_t low = cr::fragment_digits << k, high = digits - low;
    const size_t hn = g.value(high), pn = g.power(k);
    const uint64_t high_bytes = (high == low) ? perfect[k] : node_bytes(g, high, rule, perfect);
    const uint64_t product = limbs_bytes(hn + pn) + mul_need_of(std::max(hn, pn), std::min(hn, pn), false, rule).frame;
    return std::max(perfect[k], limbs_bytes(hn) + std::max(high_bytes, product));
}
// perfect[k]: the bytes of a perfect subtree of 2^k fragments, k = 0..top.
void perfect_bytes(const geometry &g, unsigned top, const mul_rule &rule, uint64_t *perfect) noexcept {
    for (unsigned k = 0; k <= top; ++k) {
        const uint64_t digits = cr::fragment_digits << k;
        if (digits <= leaf_digits) {
            perfect[k] = 0;
            continue;
        }
        const size_t hn = g.value(digits / 2), pn = g.power(k - 1);
        const uint64_t product = limbs_bytes(hn + pn) + mul_need_of(std::max(hn, pn), std::min(hn, pn), false, rule).frame;
        perfect[k] = std::max(perfect[k - 1], limbs_bytes(hn) + std::max(perfect[k - 1], product));
    }
}

// The ladder P(2^j), j = 0..top: capacities g.power(j) (top limbs may be zero), squares from j = 2 on.
uint64_t ladder_bytes(const geometry &g, unsigned top, const mul_rule &rule, uint64_t &build) noexcept {
    uint64_t storage = 0;
    build = 0;
    for (unsigned j = 0; j <= top; ++j) storage += limbs_bytes(j < 2 ? g.power(j) : 2 * g.power(j - 1));
    for (unsigned j = 2; j <= top; ++j) build = std::max(build, mul_need_of(g.power(j - 1), g.power(j - 1), true, rule).frame);
    return storage;
}

struct run {
    const exec &e;
    const geometry &g;
    const uint8_t *digits;
    const cr::DigitPlan &dp;
    const mul_rule &rule;
    const limb *power[64];
};

// out[0 .. g.value(count)) = the integer of digits [at, at + count).
bool node(const run &r, limb *out, uint64_t at, uint64_t count) noexcept {
    if (count <= leaf_digits) return cr::parse_integer_blocks(out, r.g.value(count), r.digits + at, count, leaf_digits, r.dp);
    const unsigned k = split_of(count);
    const uint64_t low = cr::fragment_digits << k, high = count - low;
    const size_t n = r.g.value(count), ln = r.g.value(low), hn = r.g.value(high), pn = r.g.power(k);
    if (!node(r, out, at + high, low)) return false;
    std::memset(out + ln, 0, (n - ln) * sizeof(limb));
    frame_scope scope(r.e.stack);
    limb *H = r.e.stack.take<limb>(hn);
    if (!node(r, H, at, high)) return false;
    limb *z = r.e.stack.take<limb>(hn + pn);
    if (hn >= pn) mul_by_rule(r.e, z, H, hn, r.power[k], pn, false, r.rule);
    else mul_by_rule(r.e, z, r.power[k], pn, H, hn, false, r.rule);
    // X = L + z << (64 t 2^k): z's limbs above n - s are zero (X < b^count)
    const size_t s = size_t(r.g.b.twos) << k, zn = std::min(hn + pn, n - s);
    for (size_t j = zn; j < hn + pn; ++j) SBN4_INVARIANT(!z[j], "radix parse: the merge within the value's limbs");
    const limb carry = core::add_n(out + s, out + s, z, zn);
    if (carry) SBN4_INVARIANT(s + zn < n && !core::add_1(out + s + zn, n - s - zn, carry), "radix parse: the merge's carry");
    return true;
}

}  // namespace

size_t radix_int_limbs(unsigned base, uint64_t count) noexcept {
    cr::base_info b;
    (void)cr::base_info_of(base, b);
    return cr::limbs_for_bits(cr::power_bits(b.base_bound, count));
}

uint64_t radix_parse_int_bytes(unsigned base, uint64_t count, const mul_rule &rule) noexcept {
    geometry g;
    SBN4_REQUIRE(cr::base_info_of(base, g.b) && g.b.odd > 1 && count >= 1, "radix parse: a base 3..63, not a power of two");
    (void)cr::base_info_of(base, g.b);
    if (count <= leaf_digits) return 0;
    const unsigned top = split_of(count);
    uint64_t perfect[64], build;
    perfect_bytes(g, top, rule, perfect);
    const uint64_t storage = ladder_bytes(g, top, rule, build);
    return storage + std::max(build, node_bytes(g, count, rule, perfect));
}

bool radix_parse_int(const exec &e, limb *out, const uint8_t *digits, uint64_t count, const cr::DigitPlan &dp,
                     const mul_rule &rule) noexcept {
    geometry g;
    (void)cr::base_info_of(dp.base, g.b);
    SBN4_REQUIRE(g.b.odd > 1 && count >= 1, "radix parse: a base 3..63, not a power of two");
    if (count <= leaf_digits) return cr::parse_integer_blocks(out, g.value(count), digits, count, leaf_digits, dp);
    frame_scope scope(e.stack);
    run r{e, g, digits, dp, rule, {}};
    const unsigned top = split_of(count);
    const auto &seed = seeds[g.b.odd];
    for (unsigned j = 0; j <= top; ++j) {
        const size_t cap = g.power(j);
        limb *p = e.stack.take<limb>(j < 2 ? cap : 2 * g.power(j - 1));
        if (j < 2) {
            const limb *src = j ? seed.p2 : seed.p1;
            const size_t have = j ? 12 : 6;
            std::memcpy(p, src, std::min(cap, have) * sizeof(limb));
            if (cap > have) std::memset(p + have, 0, (cap - have) * sizeof(limb));
        } else {
            mul_by_rule(e, p, r.power[j - 1], g.power(j - 1), r.power[j - 1], g.power(j - 1), true, rule);
            for (size_t i = cap; i < 2 * g.power(j - 1); ++i) SBN4_INVARIANT(!p[i], "radix parse: a power within its capacity");
        }
        r.power[j] = p;
    }
    return node(r, out, 0, count);
}

uint64_t radix_first_invalid(const uint8_t *digits, uint64_t count, const cr::DigitPlan &dp) noexcept {
    return cr::validate_digits(digits, size_t(count), dp.base, dp.identity ? nullptr : dp.decode);
}

}  // namespace sbn4::plan
