// SPDX-License-Identifier: LGPL-3.0-or-later
// Wide 8-lane Montgomery rings (1 <= D <= 20 digits of 52 bits; up to 1040 bits strict, 1038 bits lazy):
//   - bit packing limbs <-> 52-bit digits (UB-free)
//   - wide_setup / wide_setup_same (division-free R mod M)
//   - portable::ring8_wide<D, Lazy> (bit-identical digit-for-digit to kernel::ring8_wide<D, Lazy>)
//   - mont::ring8_wide<D, Lazy> alias selecting kernel when available, else portable.
#pragma once
#include "core/mont/backend.hpp"
#include "core/bdiv.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::core::mont {

inline void limbs_to_digits52(uint64_t *dig, unsigned D, const limb *a, size_t an) noexcept {
    for (unsigned j = 0; j < D; ++j) {
        const unsigned b = 52u * j, w = b / 64u, s = b % 64u;
        const uint64_t lo = w < an ? (a[w] >> s) : 0;
        const uint64_t hi = (s > 12u && w + 1u < an) ? (a[w + 1u] << (64u - s)) : 0;
        dig[j] = (lo | hi) & wide_digit_mask;
    }
}

inline void digits52_to_limbs(limb *a, size_t an, const uint64_t *dig, unsigned D) noexcept {
    for (size_t i = 0; i < an; ++i) a[i] = 0;
    for (unsigned j = 0; j < D; ++j) {
        const uint64_t d = dig[j] & wide_digit_mask;
        const unsigned b = 52u * j, w = b / 64u, s = b % 64u;
        if (w < an) a[w] |= d << s;
        if (s > 12u && w + 1u < an) a[w + 1u] |= d >> (64u - s);
    }
}

namespace detail {

inline bool setup_one_lane(unsigned D, bool lazy, const limb *m, size_t mn, uint64_t (&ndig)[wide_max_digits],
                           uint64_t (&twdig)[wide_max_digits], uint64_t (&onedig)[wide_max_digits],
                           uint64_t &ninv_out) noexcept {
    while (mn && m[mn - 1] == 0) --mn;
    if (!mn || !(m[0] & 1)) return false;
    const unsigned bl = unsigned(64 * (mn - 1)) + unsigned(64 - __builtin_clzll(m[mn - 1]));
    const unsigned limit = 52u * D - (lazy ? 2u : 0u);
    if (bl > limit) return false;
    for (unsigned j = 0; j < D; ++j) ndig[j] = 0, twdig[j] = 0, onedig[j] = 0;
    ninv_out = (uint64_t(0) - core::binvert_limb(m[0])) & wide_digit_mask;
    if (mn == 1 && m[0] == 1) return true;   // dummy lane: all zeros

    limbs_to_digits52(ndig, D, m, mn);
    limb tw[18] = {};
    for (size_t i = 0; i < mn; ++i) tw[i] = m[i];
    const size_t twn = mn + 1;
    tw[mn] = core::add_n(tw, tw, tw, mn);
    limbs_to_digits52(twdig, D, tw, twn - (tw[mn] == 0));

    // Division-free 2^(52*D) mod m: 2^bl - m in (0, m), then double (52*D - bl) times mod m.
    limb one[18] = {}, zeros[18] = {};
    core::sub_n(one, zeros, m, mn);
    const unsigned top_bits = bl - unsigned(64 * (mn - 1));
    if (top_bits < 64u) one[mn - 1] &= (limb(1) << top_bits) - 1;
    auto ge_m = [&]() noexcept {
        for (size_t i = mn; i-- > 0;)
            if (one[i] != m[i]) return one[i] > m[i];
        return true;
    };
    for (unsigned step = bl; step < 52u * D; ++step) {
        const limb cy = core::add_n(one, one, one, mn);
        if (cy || ge_m()) core::sub_n(one, one, m, mn);
    }
    limbs_to_digits52(onedig, D, one, mn);
    return true;
}

}  // namespace detail

template <unsigned D, bool Lazy>
bool wide_setup(const limb *const mod[8], const size_t mod_n[8], wide_moduli<D> &out) noexcept {
    static_assert(D >= 1 && D <= wide_max_digits);
    for (unsigned l = 0; l < 8; ++l) {
        uint64_t ndig[wide_max_digits], twdig[wide_max_digits], onedig[wide_max_digits];
        uint64_t ninv = 0;
        if (!mod[l] || !detail::setup_one_lane(D, Lazy, mod[l], mod_n[l], ndig, twdig, onedig, ninv)) return false;
        out.ninv[l] = ninv;
        for (unsigned j = 0; j < D; ++j) {
            out.n[j][l] = ndig[j];
            out.N[j][l] = Lazy ? twdig[j] : ndig[j];
            out.one[j][l] = onedig[j];
        }
    }
    return true;
}

template <unsigned D, bool Lazy>
bool wide_setup_same(const limb *mod, size_t mod_n, wide_moduli<D> &out) noexcept {
    static_assert(D >= 1 && D <= wide_max_digits);
    uint64_t ndig[wide_max_digits], twdig[wide_max_digits], onedig[wide_max_digits];
    uint64_t ninv = 0;
    if (!mod || !detail::setup_one_lane(D, Lazy, mod, mod_n, ndig, twdig, onedig, ninv)) return false;
    for (unsigned l = 0; l < 8; ++l) {
        out.ninv[l] = ninv;
        for (unsigned j = 0; j < D; ++j) {
            out.n[j][l] = ndig[j];
            out.N[j][l] = Lazy ? twdig[j] : ndig[j];
            out.one[j][l] = onedig[j];
        }
    }
    return true;
}

namespace portable {

template <unsigned D, bool Lazy>
struct ring8_wide {
    static_assert(D >= 1 && D <= wide_max_digits);
    static constexpr unsigned digits = D;
    static constexpr bool lazy = Lazy;
    using mask = uint8_t;
    struct value {
        uint64_t d[D][8];
    };

    wide_moduli<D> c;
    value one, r2;

    ring8_wide() = default;
    explicit ring8_wide(const wide_moduli<D> &m, bool r_squared = true) noexcept : c(m) {
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) one.d[j][l] = m.one[j][l];
        r2 = r_squared ? wide_r_squared(*this) : zero();
    }

    static value load(const uint64_t *p) noexcept {
        value x;
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) x.d[j][l] = p[8 * j + l];
        return x;
    }
    static void store(const value &x, uint64_t *p) noexcept {
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) p[8 * j + l] = x.d[j][l];
    }
    static value zero() noexcept { return value{}; }
    template <unsigned K>
    static value rotate(const value &x) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) r.d[j][l] = x.d[j][(l + K) & 7];
        return r;
    }

    value mul(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t t[D + 1] = {};
            for (unsigned i = 0; i < D; ++i) {
                const uint64_t bi = b.d[i][l];
                for (unsigned j = 0; j < D; ++j) {
                    t[j] = lo(t[j], a.d[j][l], bi);
                    t[j + 1] = hi(t[j + 1], a.d[j][l], bi);
                }
                const uint64_t m = lo(0, t[0], c.ninv[l]);
                if constexpr (D > 1) {
                    t[1] = hi(t[1] + carry(t[0]), m, c.n[0][l]);
                    for (unsigned j = 1; j < D; ++j) {
                        t[j] = lo(t[j], m, c.n[j][l]);
                        t[j + 1] = hi(t[j + 1], m, c.n[j][l]);
                    }
                    for (unsigned j = 0; j < D; ++j) t[j] = t[j + 1];
                    t[D] = 0;
                } else {
                    t[0] = hi(t[1] + carry(t[0]), m, c.n[0][l]);
                    t[1] = 0;
                }
            }
            finish_lane(l, t, r);
        }
        return r;
    }

    value sqr(const value &a) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t s[2 * D] = {};
            for (unsigned i = 0; i < D; ++i)
                for (unsigned j = i + 1; j < D; ++j) {
                    s[i + j] = lo(s[i + j], a.d[i][l], a.d[j][l]);
                    s[i + j + 1] = hi(s[i + j + 1], a.d[i][l], a.d[j][l]);
                }
            for (unsigned k = 1; k + 1 < 2 * D; ++k) s[k] += s[k];
            for (unsigned i = 0; i < D; ++i) {
                s[2 * i] = lo(s[2 * i], a.d[i][l], a.d[i][l]);
                s[2 * i + 1] = hi(s[2 * i + 1], a.d[i][l], a.d[i][l]);
            }
            for (unsigned i = 0; i < D; ++i) {
                const uint64_t m = lo(0, s[i], c.ninv[l]);
                s[i + 1] = hi(s[i + 1] + carry(s[i]), m, c.n[0][l]);
                for (unsigned j = 1; j < D; ++j) {
                    s[i + j] = lo(s[i + j], m, c.n[j][l]);
                    s[i + j + 1] = hi(s[i + j + 1], m, c.n[j][l]);
                }
            }
            finish_lane(l, s + D, r);
        }
        return r;
    }

    value add(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                const uint64_t s = a.d[0][l] + b.d[0][l], d = s - c.N[0][l];
                r.d[0][l] = s < d ? s : d;
            } else {
                uint64_t sc = 0, br = 0, sa[D], da[D];
                for (unsigned j = 0; j + 1 < D; ++j) {
                    const uint64_t ab = a.d[j][l] + b.d[j][l], rs = ab + sc;
                    sa[j] = rs & wide_digit_mask;
                    sc = rs >> 52;
                    const uint64_t rd = (ab - c.N[j][l]) + br;
                    da[j] = rd & wide_digit_mask;
                    br = srai52(rd);
                }
                const uint64_t ab = a.d[D - 1][l] + b.d[D - 1][l];
                sa[D - 1] = ab + sc;
                da[D - 1] = (ab - c.N[D - 1][l]) + br;
                const bool below = da[D - 1] >> 63;
                for (unsigned j = 0; j < D; ++j) r.d[j][l] = below ? sa[j] : da[j];
            }
        }
        return r;
    }

    value sub(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                const uint64_t d = a.d[0][l] - b.d[0][l], e = d + c.N[0][l];
                r.d[0][l] = d < e ? d : e;
            } else {
                uint64_t br = 0, da[D];
                for (unsigned j = 0; j + 1 < D; ++j) {
                    const uint64_t rd = (a.d[j][l] - b.d[j][l]) + br;
                    da[j] = rd & wide_digit_mask;
                    br = srai52(rd);
                }
                da[D - 1] = (a.d[D - 1][l] - b.d[D - 1][l]) + br;
                const bool below = da[D - 1] >> 63;
                uint64_t ec = 0;
                for (unsigned j = 0; j + 1 < D; ++j) {
                    const uint64_t re = da[j] + c.N[j][l] + ec;
                    const uint64_t ej = re & wide_digit_mask;
                    ec = re >> 52;
                    r.d[j][l] = below ? ej : da[j];
                }
                const uint64_t elast = da[D - 1] + c.N[D - 1][l] + ec;
                r.d[D - 1][l] = below ? elast : da[D - 1];
            }
        }
        return r;
    }

    value neg(const value &a) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t o = 0;
            for (unsigned j = 0; j < D; ++j) o |= a.d[j][l];
            if (o == 0) {
                for (unsigned j = 0; j < D; ++j) r.d[j][l] = 0;
            } else if constexpr (D == 1) {
                r.d[0][l] = c.N[0][l] - a.d[0][l];
            } else {
                uint64_t br = 0;
                for (unsigned j = 0; j + 1 < D; ++j) {
                    const uint64_t rd = (c.N[j][l] - a.d[j][l]) + br;
                    r.d[j][l] = rd & wide_digit_mask;
                    br = srai52(rd);
                }
                r.d[D - 1][l] = (c.N[D - 1][l] - a.d[D - 1][l]) + br;
            }
        }
        return r;
    }

    value halve(const value &a) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            const bool odd = (a.d[0][l] & 1ull) != 0;
            if constexpr (D == 1) {
                const uint64_t s = a.d[0][l] + (odd ? c.n[0][l] : 0ull);
                r.d[0][l] = s >> 1;
            } else {
                uint64_t cy = 0, s[D];
                for (unsigned j = 0; j + 1 < D; ++j) {
                    const uint64_t sum = a.d[j][l] + (odd ? c.n[j][l] : 0ull) + cy;
                    s[j] = sum & wide_digit_mask;
                    cy = sum >> 52;
                }
                s[D - 1] = a.d[D - 1][l] + (odd ? c.n[D - 1][l] : 0ull) + cy;
                for (unsigned j = 0; j + 1 < D; ++j) r.d[j][l] = (s[j] >> 1) | ((s[j + 1] & 1ull) << 51);
                r.d[D - 1][l] = s[D - 1] >> 1;
            }
        }
        return r;
    }

    value canonical(const value &a) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                const uint64_t d = a.d[0][l] - c.n[0][l];
                r.d[0][l] = a.d[0][l] < d ? a.d[0][l] : d;
            } else {
                subtract_n_lane(l, a, r);
            }
        }
        return r;
    }

    static value select(mask m, const value &a, const value &b) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) r.d[j][l] = (m >> l & 1) ? a.d[j][l] : b.d[j][l];
        return r;
    }
    mask is_zero(const value &a) const noexcept {
        const value v = canonical(a);
        mask m = 0;
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t o = 0;
            for (unsigned j = 0; j < D; ++j) o |= v.d[j][l];
            m |= mask(o == 0) << l;
        }
        return m;
    }
    mask equal(const value &a, const value &b) const noexcept { return is_zero(sub(a, b)); }
    value to(const value &x) const noexcept { return mul(x, r2); }
    value from(const value &x) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t t[D + 1] = {};
            for (unsigned j = 0; j < D; ++j) t[j] = x.d[j][l];
            for (unsigned i = 0; i < D; ++i) {
                const uint64_t m = lo(0, t[0], c.ninv[l]);
                if constexpr (D > 1) {
                    t[1] = hi(t[1] + carry(t[0]), m, c.n[0][l]);
                    for (unsigned j = 1; j < D; ++j) {
                        t[j] = lo(t[j], m, c.n[j][l]);
                        t[j + 1] = hi(t[j + 1], m, c.n[j][l]);
                    }
                    for (unsigned j = 0; j < D; ++j) t[j] = t[j + 1];
                    t[D] = 0;
                } else {
                    t[0] = hi(t[1] + carry(t[0]), m, c.n[0][l]);
                    t[1] = 0;
                }
            }
            finish_lane(l, t, r);
        }
        return canonical(r);
    }

private:
    using u128 = unsigned __int128;
    static uint64_t lo(uint64_t acc, uint64_t x, uint64_t y) noexcept {
        return acc + (uint64_t(u128(x & wide_digit_mask) * (y & wide_digit_mask)) & wide_digit_mask);
    }
    static uint64_t hi(uint64_t acc, uint64_t x, uint64_t y) noexcept {
        return acc + uint64_t((u128(x & wide_digit_mask) * (y & wide_digit_mask)) >> 52);
    }
    static uint64_t srai52(uint64_t x) noexcept { return uint64_t(int64_t(x) >> 52); }
    static uint64_t carry(uint64_t x) noexcept { return (x + wide_digit_mask) >> 52; }

    void finish_lane(unsigned l, const uint64_t *acc, value &r) const noexcept {
        uint64_t cy = 0, tmp[D];
        for (unsigned j = 0; j + 1 < D; ++j) {
            const uint64_t s = acc[j] + cy;
            tmp[j] = s & wide_digit_mask;
            cy = s >> 52;
        }
        tmp[D - 1] = acc[D - 1] + cy;
        if constexpr (Lazy) {
            for (unsigned j = 0; j < D; ++j) r.d[j][l] = tmp[j];
        } else if constexpr (D == 1) {
            const uint64_t d = tmp[0] - c.n[0][l];
            r.d[0][l] = tmp[0] < d ? tmp[0] : d;
        } else {
            uint64_t br = 0, da[D];
            for (unsigned j = 0; j + 1 < D; ++j) {
                const uint64_t rd = (tmp[j] - c.n[j][l]) + br;
                da[j] = rd & wide_digit_mask;
                br = srai52(rd);
            }
            da[D - 1] = (tmp[D - 1] - c.n[D - 1][l]) + br;
            const bool below = da[D - 1] >> 63;
            for (unsigned j = 0; j < D; ++j) r.d[j][l] = below ? tmp[j] : da[j];
        }
    }

    void subtract_n_lane(unsigned l, const value &a, value &r) const noexcept {
        uint64_t br = 0, da[D];
        for (unsigned j = 0; j + 1 < D; ++j) {
            const uint64_t rd = (a.d[j][l] - c.n[j][l]) + br;
            da[j] = rd & wide_digit_mask;
            br = srai52(rd);
        }
        da[D - 1] = (a.d[D - 1][l] - c.n[D - 1][l]) + br;
        const bool below = da[D - 1] >> 63;
        for (unsigned j = 0; j < D; ++j) r.d[j][l] = below ? a.d[j][l] : da[j];
    }
};

}  // namespace portable

#if SBN4_CORE_MONT_RING8_WIDE_KERNEL
template <unsigned D, bool Lazy>
using ring8_wide = kernel::ring8_wide<D, Lazy>;
#else
template <unsigned D, bool Lazy>
using ring8_wide = portable::ring8_wide<D, Lazy>;
#endif

}  // namespace sbn4::core::mont
