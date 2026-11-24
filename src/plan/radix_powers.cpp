// SPDX-License-Identifier: LGPL-3.0-or-later
// The powers of the radix trees (plan/radix_powers.hpp).
#include "plan/radix_powers.hpp"
#include "core/radix/word_base.hpp"
#include "core/word.hpp"
#include "common/algo.hpp"
#include <array>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;
using u128 = unsigned __int128;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

struct seed_powers {
    limb p[2][12];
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
                for (size_t i = 0; i < 12; ++i) out[o].p[0][i] = x[i];
        }
        for (size_t i = 0; i < 12; ++i) out[o].p[1][i] = x[i];
    }
    return out;
}
constexpr auto seeds = make_seeds();

size_t cap(const cr::base_info &b, uint64_t m) noexcept { return cr::power_limbs(b, m); }

// r = seed m (1 or 2) at its capacity.
void seed_into(limb *r, const cr::base_info &b, uint64_t m) noexcept {
    const size_t c = cap(b, m);
    std::memcpy(r, seeds[b.odd].p[m - 1], sbn4::algo::min<size_t>(c, 12) * sizeof(limb));
    if (c > 12) std::memset(r + 12, 0, (c - 12) * sizeof(limb));
}

// w = o^r, r < 64: at most 6 limbs (63^63 < 2^377); returns its limbs. By words o^K (the largest power below 2^64,
// core::radix::word_bases), at most three multiplications.
size_t small_power(limb *w, unsigned o, unsigned r) noexcept {
    const auto &wb = cr::word_bases[o];
    w[0] = 1;
    size_t n = 1;
    while (r) {
        const unsigned k = sbn4::algo::min(r, wb.digits);
        limb p = wb.power;
        if (k < wb.digits) {
            p = 1;
            for (unsigned j = 0; j < k; ++j) p *= o;
        }
        if (const limb c = core::mul_1(w, w, n, p)) w[n++] = c;
        r -= k;
    }
    return n;
}

}  // namespace

const limb *radix_seed_power(unsigned odd, unsigned k) noexcept { return seeds[odd].p[k]; }

uint64_t radix_power_square_bytes(const cr::base_info &b, uint64_t m, const mul_rule &rule) noexcept {
    return mul_need_of(cap(b, m), cap(b, m), true, rule).frame;
}

void radix_power_square(const exec &e, limb *r, const limb *p, const cr::base_info &b, uint64_t m,
                        const mul_rule &rule) noexcept {
    const size_t c = cap(b, m), c2 = cap(b, 2 * m);
    mul_by_rule(e, r, p, c, p, c, true, rule);
    for (size_t i = c2; i < 2 * c; ++i) SBN4_INVARIANT(!r[i], "radix power: within its capacity");
}

// Binary exponentiation from the top bit: x = P(top bits), squared (and times P(1)) per bit, in two buffers of
// 2 cap(m) + cap(1) limbs.
uint64_t radix_power_bytes(const cr::base_info &b, uint64_t m, const mul_rule &rule) noexcept {
    if (m <= 2) return 0;
    const size_t big = 2 * cap(b, m) + cap(b, 1);
    uint64_t x = m >> (63 - __builtin_clzll(m) - 1);   // the top two bits: 2 or 3
    uint64_t need = x == 3 ? mul_need_of(cap(b, 2), cap(b, 1), false, rule).frame : 0;
    for (int bit = 62 - __builtin_clzll(m); bit-- > 0;) {
        need = sbn4::algo::max(need, mul_need_of(cap(b, x), cap(b, x), true, rule).frame);
        x *= 2;
        if ((m >> bit) & 1) {
            need = sbn4::algo::max(need, mul_need_of(cap(b, x), cap(b, 1), false, rule).frame);
            ++x;
        }
    }
    return 2 * limbs_bytes(big) + need;
}

void radix_power(const exec &e, limb *r, const cr::base_info &b, uint64_t m, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(m >= 1 && b.odd > 1, "radix power: m >= 1, an odd part above 1");
    if (m <= 2) return seed_into(r, b, m);
    frame_scope scope(e.stack);
    const size_t big = 2 * cap(b, m) + cap(b, 1);
    limb *x = e.stack.take<limb>(big), *y = e.stack.take<limb>(big);
    uint64_t have = m >> (63 - __builtin_clzll(m) - 1);
    if (have == 3) {   // P(3) = P(2) P(1)
        mul_by_rule(e, x, seeds[b.odd].p[1], cap(b, 2), seeds[b.odd].p[0], cap(b, 1), false, rule);
    } else {
        seed_into(x, b, 2);
    }
    for (int bit = 62 - __builtin_clzll(m); bit-- > 0;) {
        mul_by_rule(e, y, x, cap(b, have), x, cap(b, have), true, rule);
        have *= 2;
        std::swap(x, y);
        if ((m >> bit) & 1) {
            mul_by_rule(e, y, x, cap(b, have), seeds[b.odd].p[0], cap(b, 1), false, rule);
            ++have;
            std::swap(x, y);
        }
    }
    std::memcpy(r, x, cap(b, m) * sizeof(limb));
}

size_t radix_odd_power_limbs(const cr::base_info &b, uint64_t count) noexcept {
    const uint64_t m = count / 64;
    const unsigned r = unsigned(count % 64);
    limb w[6];
    const size_t wl = small_power(w, b.odd, r);
    return m ? cap(b, m) + (r ? wl : 0) : wl;
}

uint64_t radix_odd_power_bytes(const cr::base_info &b, uint64_t count, const mul_rule &rule) noexcept {
    const uint64_t m = count / 64;
    const unsigned r = unsigned(count % 64);
    if (!m) return 0;
    if (!r) return radix_power_bytes(b, m, rule);
    limb w[6];
    const size_t wl = small_power(w, b.odd, r);
    return limbs_bytes(cap(b, m)) + sbn4::algo::max(radix_power_bytes(b, m, rule), mul_need_of(cap(b, m), wl, false, rule).frame);
}

void radix_odd_power(const exec &e, limb *r, const cr::base_info &b, uint64_t count, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(count >= 1 && b.odd > 1, "radix power: count >= 1, an odd part above 1");
    const uint64_t m = count / 64;
    limb w[6];
    const size_t wl = small_power(w, b.odd, unsigned(count % 64));
    if (!m) return (void)std::memcpy(r, w, wl * sizeof(limb));
    if (count % 64 == 0) return radix_power(e, r, b, m, rule);
    frame_scope scope(e.stack);
    limb *p = e.stack.take<limb>(cap(b, m));
    radix_power(e, p, b, m, rule);
    mul_by_rule(e, r, p, cap(b, m), w, wl, false, rule);
}

}  // namespace sbn4::plan
