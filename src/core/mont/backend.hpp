// SPDX-License-Identifier: LGPL-3.0-or-later
// Backends for S-tier fixed-width Montgomery arithmetic (core/mont):
//   - kernel::mul_cios / kernel::redc: scalar ADX/BMI2 fixed-width CIOS and Montgomery reduction (n in [1, 16]);
//   - wide_moduli<D> / kernel::ring8_wide<D, Lazy>: 8-lane IFMA Montgomery ring up to D = 20 digits (1040 bits).
#pragma once
#include "core/word.hpp"
#include <cstdint>

namespace sbn4::core::mont {

inline constexpr unsigned wide_max_digits = 20;
inline constexpr uint64_t wide_digit_mask = (uint64_t(1) << 52) - 1;

// Per-lane constants of the 8-lane wide Montgomery rings (1 <= D <= wide_max_digits).
// Digits are lane-major per digit: x.d[j][l] is 52-bit digit j of lane l. Unused lanes take modulus 1 (all zeros).
template <unsigned D>
struct wide_moduli {
    static_assert(D >= 1 && D <= wide_max_digits);
    alignas(64) uint64_t n[D][8];
    alignas(64) uint64_t N[D][8];     // add/sub reduction modulus: n (strict), 2*n (lazy)
    alignas(64) uint64_t ninv[8];     // -n^-1 mod 2^52
    alignas(64) uint64_t one[D][8];   // 2^(52*D) mod n (1 in Montgomery form)
};

// R^2 mod n in every lane from R mod n = 2^(52*D) mod n, canonical, via ring operations so kernel and reference match.
template <class Ring>
inline typename Ring::value wide_r_squared(const Ring &r) noexcept {
    constexpr unsigned E = 52 * Ring::digits;
    typename Ring::value x = r.add(r.one, r.one);
    for (int i = 30 - __builtin_clz(E); i >= 0; --i) {
        x = r.sqr(x);
        if ((E >> i) & 1u) x = r.add(x, x);
    }
    return r.canonical(x);
}

namespace kernel {

// r[0..n) = (a * b * 2^(-64*n)) mod m, where inv = -m[0]^-1 mod 2^64, n in [1, 16], and a, b < m.
// r may alias a or b; a may equal b; stack only, zero allocations.
void mul_cios(limb *r, const limb *a, const limb *b, const limb *m, limb inv, size_t n) noexcept;

// r[0..n) = (a^2 * 2^(-64*n)) mod m, where inv = -m[0]^-1 mod 2^64, n in [1, 16], and a < m.
// r may alias a; stack only, zero allocations.
void sqr_mont(limb *r, const limb *a, const limb *m, limb inv, size_t n) noexcept;

// r[0..n) = (t * 2^(-64*n)) mod m for t[0..2*n) < m * 2^(64*n), overwriting t[0..2*n). n in [1, 16].
void redc(limb *r, limb *t, const limb *m, limb inv, size_t n) noexcept;

// Register-resident 2-limb (128-bit) Montgomery exponentiation: r[0..2) = a_mont^e mod m (Montgomery form).
// Preconditions: m[1] != 0, m[0] & 1, inv = -m[0]^-1 mod 2^64, a_mont < m, en >= 1, e[en - 1] != 0; r may alias a_mont/e/m.
void pow_mont_2(limb *r, const limb *a_mont, const limb *e, size_t en, const limb *m, limb inv) noexcept;

// Register-resident 2-limb (128-bit) modular exponentiation: r[0..rn) = a0^e mod m (plain residue, stripped).
// Preconditions: m[1] != 0, m[0] & 1, a0 < m (a0n in [0, 2]), e[0..en) arbitrary; r may alias a0/e/m.
void powmod_2(limb *r, size_t &rn, const limb *a0, size_t a0n, const limb *e, size_t en, const limb *m) noexcept;

}  // namespace kernel
}  // namespace sbn4::core::mont

extern "C" {
void sbn4_mont_mul_2(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_3(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_4(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_5(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_6(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_7(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_8(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_9(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_10(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_11(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_mul_12(uint64_t *, const uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_2(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_3(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_4(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_5(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_6(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_7(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_8(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_9(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_10(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_11(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_12(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_13(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_14(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_15(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_redc_16(uint64_t *, uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_sqr_2(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_sqr_3(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_mont_sqr_4(uint64_t *, const uint64_t *, const uint64_t *, uint64_t) noexcept;
void sbn4_sqr_9(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_10(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_11(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_12(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_13(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_14(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_15(uint64_t *, const uint64_t *) noexcept;
void sbn4_sqr_16(uint64_t *, const uint64_t *) noexcept;
}

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512IFMA__)
#include "core/mont/avx512/ring8_wide.hpp"
#define SBN4_CORE_MONT_RING8_WIDE_KERNEL 1
#else
#define SBN4_CORE_MONT_RING8_WIDE_KERNEL 0
#endif
