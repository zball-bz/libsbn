// SPDX-License-Identifier: LGPL-3.0-or-later
// Ring arithmetic context modulo N >= 2 (odd or even, arbitrary limb width k >= 1) for sbn4::poly.
// Zero heap allocation, zero TLS; all multi-limb storage lives in caller-owned frames.
#pragma once
#include "common/algo.hpp"
#include "common/check.hpp"
#include "common/frame.hpp"
#include "core/div_word.hpp"
#include "core/mont/mont.hpp"
#include "core/word.hpp"
#include "nt/word.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sbn4::poly {

using core::limb;
using u128 = unsigned __int128;

inline constexpr size_t take_bytes(size_t n, size_t alignment = 64) noexcept {
    return (n + alignment - 1) & ~(alignment - 1);
}

inline size_t strip_limbs(const limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

inline int cmp_n(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

inline bool is_zero_n(const limb *a, size_t n) noexcept {
    limb o = 0;
    for (size_t i = 0; i < n; ++i) o |= a[i];
    return o == 0;
}

// Ring arithmetic descriptor for Z / N Z (N >= 2, nm limbs, m[nm - 1] != 0).
struct mod_ring {
    const limb *m = nullptr;   // persistent copy of modulus (nm limbs)
    size_t nm = 0;
    size_t bits = 0;           // exact bit-length of N
    size_t D = 0;              // radix-2^52 digit count ceil(bits / 52)
    unsigned lz = 0;           // clz(m[nm - 1])
    limb m_top_norm = 0;       // top limb of (N << lz), >= 2^63
    limb m_inv21 = 0;          // core::reciprocal_2by1(m_top_norm)
    bool odd = false;
    bool mont_domain = false;  // caller-selected Montgomery representation (odd N only)
    nt::mont64 m64{3};         // active when nm == 1 && odd
    core::mont::ctx mfix{};    // active when 2 <= nm <= core::mont::max_limbs && odd

    void init(const limb *m_persistent, size_t n_in, bool use_mont) noexcept {
        SBN4_REQUIRE(n_in >= 1 && m_persistent[n_in - 1] != 0, "poly::mod_ring: normalized modulus");
        SBN4_REQUIRE(n_in > 1 || m_persistent[0] >= 2, "poly::mod_ring: modulus >= 2");
        m = m_persistent;
        nm = n_in;
        lz = unsigned(__builtin_clzll(m[nm - 1]));
        bits = nm * 64 - lz;
        D = (bits + 51) / 52;
        if (nm == 1) {
            m_top_norm = m[0] << lz;
        } else {
            m_top_norm = (m[nm - 1] << lz) | (lz ? (m[nm - 2] >> (64 - lz)) : 0);
        }
        m_inv21 = core::divword::reciprocal_2by1(m_top_norm);
        odd = (m[0] & 1) != 0;
        mont_domain = odd && use_mont;
        if (odd) {
            if (nm == 1) {
                m64 = nt::mont64(m[0]);
            } else if (nm <= core::mont::max_limbs) {
                core::mont::init(mfix, m, nm);
            }
        }
    }

    // Reduce arbitrary x[0 .. nm] (nm + 1 limbs) mod N into r[0 .. nm) in O(nm) time.
    // Works for ANY odd or even N >= 2 and ANY nm >= 1. r may alias x.
    void reduce_n_plus_1(limb *r, const limb *x) const noexcept {
        if (nm == 1) {
            limb x1 = x[1];
            if (x1 >= m[0]) {
                const limb top2 = lz ? (x1 >> (64 - lz)) : 0;
                limb rem1 = 0;
                (void)core::divword::div_2by1(rem1, top2, x1 << lz, m_top_norm, m_inv21);
                x1 = rem1 >> lz;
            }
            const limb nh = (x1 << lz) | (lz ? (x[0] >> (64 - lz)) : 0);
            const limb nl = x[0] << lz;
            limb rem = 0;
            (void)core::divword::div_2by1(rem, nh, nl, m_top_norm, m_inv21);
            r[0] = rem >> lz;
            return;
        }

        // Copy x into r[0..nm) with separate top limb x_top so r may alias x.
        limb x_top = x[nm];
        if (r != x) std::memcpy(r, x, nm * sizeof(limb));

        // Step A (rare; skipped whenever x < 2^64 * N, which always holds for Explicit CRT):
        // reduce top nm limbs (x_top, r[nm-1 .. 1]) mod N so (x_top, r[nm-1..1]) < N.
        if (x_top >= m[nm - 1]) {
            const limb top2 = lz ? (x_top >> (64 - lz)) : 0;
            const limb nh = (x_top << lz) | (lz ? (r[nm - 1] >> (64 - lz)) : 0);
            limb rem_u = 0;
            const limb q_hi = core::divword::div_2by1(rem_u, top2, nh, m_top_norm, m_inv21);
            if (q_hi) {
                limb br = core::submul_1(r + 1, m, nm - 1, q_hi);
                // Top limb subtraction: (x_top) - q_hi * m[nm-1] - br (can borrow by at most 2).
                const u128 sub_top = u128(q_hi) * m[nm - 1] + br;
                if (u128(x_top) >= sub_top) {
                    x_top -= limb(sub_top);
                } else {
                    u128 diff = sub_top - u128(x_top);
                    x_top = 0;
                    while (diff) {
                        const limb cy = core::add_n(r + 1, r + 1, m, nm - 1);
                        const u128 add_top = u128(m[nm - 1]) + cy;
                        if (add_top >= diff) {
                            x_top = limb(add_top - diff);
                            diff = 0;
                        } else {
                            diff -= add_top;
                        }
                    }
                }
            }
            // Now (x_top, r[nm-1..1]) < 2*N; subtract N if >= N.
            while (x_top > m[nm - 1] || (x_top == m[nm - 1] && cmp_n(r + 1, m, nm - 1) >= 0)) {
                const limb br = core::sub_n(r + 1, r + 1, m, nm - 1);
                x_top -= m[nm - 1] + br;
            }
        }

        // Step B: (x_top, r[nm-1 .. 1]) < N is guaranteed, so x_top < 2^(64 - lz) and nh <= m_top_norm.
        const limb nh = (x_top << lz) | (lz ? (r[nm - 1] >> (64 - lz)) : 0);
        const limb nl = (r[nm - 1] << lz) | (lz ? (r[nm - 2] >> (64 - lz)) : 0);
        limb q = 0;
        if (nh >= m_top_norm) {
            q = ~limb(0);
        } else {
            limb rem_unused = 0;
            q = core::divword::div_2by1(rem_unused, nh, nl, m_top_norm, m_inv21);
        }
        if (q) {
            const limb br = core::submul_1(r, m, nm, q);
            if (x_top >= br) {
                x_top -= br;
            } else {
                limb diff = br - x_top;
                x_top = 0;
                while (diff) {
                    const limb cy = core::add_n(r, r, m, nm);
                    diff -= cy;
                }
            }
        }
        while (x_top) {
            const limb br = core::sub_n(r, r, m, nm);
            x_top -= br;
        }
        while (cmp_n(r, m, nm) >= 0) (void)core::sub_n(r, r, m, nm);
    }

    // Standard modular add/sub/neg in [0, N) (works identically in standard and Montgomery domain!).
    void add(limb *r, const limb *a, const limb *b) const noexcept {
        if (nm == 1) {
            const limb t = m[0] - b[0];
            r[0] = a[0] >= t ? a[0] - t : a[0] + b[0];
            return;
        }
        if (nm == 2) {
            const u128 av = (u128(a[1]) << 64) | a[0];
            const u128 bv = (u128(b[1]) << 64) | b[0];
            const u128 mv = (u128(m[1]) << 64) | m[0];
            const u128 t = mv - bv;
            const u128 rv = av >= t ? av - t : av + bv;
            r[0] = limb(rv);
            r[1] = limb(rv >> 64);
            return;
        }
        const limb cy = core::add_n(r, a, b, nm);
        if (cy || cmp_n(r, m, nm) >= 0) (void)core::sub_n(r, r, m, nm);
    }

    void sub(limb *r, const limb *a, const limb *b) const noexcept {
        if (nm == 1) {
            r[0] = a[0] >= b[0] ? a[0] - b[0] : a[0] - b[0] + m[0];
            return;
        }
        if (nm == 2) {
            const u128 av = (u128(a[1]) << 64) | a[0];
            const u128 bv = (u128(b[1]) << 64) | b[0];
            const u128 mv = (u128(m[1]) << 64) | m[0];
            const u128 rv = av >= bv ? av - bv : av - bv + mv;
            r[0] = limb(rv);
            r[1] = limb(rv >> 64);
            return;
        }
        if (core::sub_n(r, a, b, nm)) (void)core::add_n(r, r, m, nm);
    }

    void neg(limb *r, const limb *a) const noexcept {
        if (is_zero_n(a, nm)) {
            std::memset(r, 0, nm * sizeof(limb));
            return;
        }
        (void)core::sub_n(r, m, a, nm);
    }

    void set_zero(limb *r) const noexcept { std::memset(r, 0, nm * sizeof(limb)); }

    void set_one(limb *r) const noexcept {
        std::memset(r, 0, nm * sizeof(limb));
        if (!mont_domain) {
            r[0] = 1;
        } else if (nm == 1) {
            r[0] = m64.one;
        } else if (nm <= core::mont::max_limbs) {
            std::memcpy(r, mfix.one, nm * sizeof(limb));
        } else {
            // For big_mont, caller sets r = R mod N via poly_mod_ctx::one_domain.
            r[0] = 1;
        }
    }

    // Small-width modular multiply (nm <= 16 && odd, or nm == 1).
    void mul_small(limb *r, const limb *a, const limb *b) const noexcept {
        if (nm == 1) {
            if (odd) {
                if (mont_domain) {
                    r[0] = m64.mul(a[0], b[0]);
                } else {
                    // Standard domain odd word: a * b mod m via mont64::redc? Needs to(a).
                    // Direct 2by1 is faster when only 1 mul!
                    const u128 p = u128(a[0]) * b[0];
                    limb rem = 0;
                    const limb lo = limb(p), hi = limb(p >> 64);
                    const limb nh = (hi << lz) | (lz ? (lo >> (64 - lz)) : 0);
                    const limb nl = lo << lz;
                    (void)core::divword::div_2by1(rem, nh, nl, m_top_norm, m_inv21);
                    r[0] = rem >> lz;
                }
            } else {
                const u128 p = u128(a[0]) * b[0];
                limb rem = 0;
                const limb lo = limb(p), hi = limb(p >> 64);
                const limb nh = (hi << lz) | (lz ? (lo >> (64 - lz)) : 0);
                const limb nl = lo << lz;
                (void)core::divword::div_2by1(rem, nh, nl, m_top_norm, m_inv21);
                r[0] = rem >> lz;
            }
            return;
        }
        SBN4_REQUIRE(odd && nm <= core::mont::max_limbs, "poly::mod_ring::mul_small range");
        if (mont_domain) {
            core::mont::mul(mfix, r, a, b);
        } else {
            limb am[core::mont::max_limbs];
            core::mont::to(mfix, am, a);
            core::mont::mul(mfix, r, am, b);
        }
    }
};

}  // namespace sbn4::poly
