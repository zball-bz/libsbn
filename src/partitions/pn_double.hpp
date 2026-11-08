// SPDX-License-Identifier: LGPL-3.0-or-later
// Phase C's double terms (docs/design/partitions.md 4.5; docs/proofs/partitions.md 4d).
//
// A small term whose bound lambda (log2 of M e^X plus 1.9) is at most T + pn_double_bits is computed in IEEE double
// instead of the fp kernels: t' = q R P V with
//   X = C / k as a double-double (Ch + Cl from C's top limbs, the division's exact remainder by fma),
//   e^X = 2^j p(r), r = X - j ln 2 (ln 2 in two parts, j < 2^7), p the degree-13 Taylor polynomial by Horner (fma),
//   V = e^X (1 - y) + e^-X (1 + y), y = k / Ch,
//   P = prod cos(pi a / b): cos(theta) for a / b <= 1/4, else sin(pi (b - 2 a) / 2b), theta in [0, pi / 4], Taylor
//       polynomials of degree 18 and 19 in theta (Horner in theta^2),
// every coefficient the double nearest to it. The proof bounds |t' - q R P V| by (4.6 m + 7.3) u q R e^X (u = 2^-53,
// m the angles), within 0.32 2^T of the term for lambda <= T + 48 and any m <= 15; the gate (tests/gate/pn_gate.cpp)
// checks the bound against the fp reference. Contraction is off: every fused operation is an explicit fma.
#pragma once
#include "nt/hrr.hpp"
#include <bit>
#include <cmath>
#include <cstdint>

namespace sbn4::partitions::detail {

inline constexpr int64_t pn_double_bits = 48;   // lambda <= T + 48: the term in doubles

// the shared doubles of one n: C = Ch + Cl exactly (Ch the double nearest to C's top two limbs), q R per (r3, r2)
struct pn_dconst {
    double Ch = 0, Cl = 0;
    double G[2][2] = {};
};

// 2^e for |e| < 1023, exactly
inline double pn_pow2(int64_t e) noexcept { return std::bit_cast<double>(uint64_t(1023 + e) << 52); }

// x = hi B + lo (B = 2^64) scaled by 2^sc: h = the double nearest to x 2^sc, l = x 2^sc - h exactly (x < 2^105 and
// |x - h| < 2^52 units of 2^sc; no overflow or underflow)
inline void pn_split(uint64_t hi, uint64_t lo, int64_t sc, double &h, double &l) noexcept {
    const unsigned __int128 x = (unsigned __int128)hi << 64 | lo;
    const double hx = double(x);   // (u128 -> double rounds to nearest)
    const __int128 d = __int128(x) - __int128((unsigned __int128)hx);
    h = hx * pn_pow2(sc);
    l = double(int64_t(d)) * pn_pow2(sc);
}

// e^r for |r| <= 0.3467: sum_{i <= 13} r^i / i! by Horner
inline double pn_exp_r(double r) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr double c[14] = {0x1p+0, 0x1p+0, 0x1p-1, 0x1.5555555555555p-3, 0x1.5555555555555p-5, 0x1.1111111111111p-7,
                              0x1.6c16c16c16c17p-10, 0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19,
                              0x1.27e4fb7789f5cp-22, 0x1.ae64567f544e4p-26, 0x1.1eed8eff8d898p-29, 0x1.6124613a86d09p-33};
    double p = c[13];
    for (int i = 12; i >= 0; --i) p = std::fma(r, p, c[i]);
    return p;
}
// cos t and sin t for 0 <= t <= pi / 4 (z = t^2 rounded)
inline double pn_cos_q(double t) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr double c[10] = {0x1p+0, -0x1p-1, 0x1.5555555555555p-5, -0x1.6c16c16c16c17p-10, 0x1.a01a01a01a01ap-16,
                              -0x1.27e4fb7789f5cp-22, 0x1.1eed8eff8d898p-29, -0x1.93974a8c07c9dp-37,
                              0x1.ae7f3e733b81fp-45, -0x1.6827863b97d97p-53};
    const double z = t * t;
    double p = c[9];
    for (int i = 8; i >= 0; --i) p = std::fma(z, p, c[i]);
    return p;
}
inline double pn_sin_q(double t) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr double c[9] = {0x1p+0, -0x1.5555555555555p-3, 0x1.1111111111111p-7, -0x1.a01a01a01a01ap-13,
                             0x1.71de3a556c734p-19, -0x1.ae64567f544e4p-26, 0x1.6124613a86d09p-33,
                             -0x1.ae7f3e733b81fp-41, 0x1.952c77030ad4ap-49};
    const double z = t * t;
    double p = c[8];
    for (int i = 7; i >= 0; --i) p = std::fma(z, p, c[i]);
    return t * p;
}

// t' = q R P V of term k (>= 0; the term is sign 2^(twos - r2 - 1) t'); k < 2^53, every angle's den < 2^53, X > 2
inline double pn_double_term(const pn_dconst &D, uint64_t k, const nt::hrr_value &hv) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr double ln2_h = 0x1.62e42fefa39efp-1, ln2_l = 0x1.abc9e3b39803fp-56, inv_ln2 = 0x1.71547652b82fep+0;
    constexpr double pi_h = 0x1.921fb54442d18p+1;
    const double kd = double(k);
    // X = xh + xl: the remainder ch - xh k is exact
    const double xh = D.Ch / kd;
    const double xl = (std::fma(-xh, kd, D.Ch) + D.Cl) / kd;
    // e^X = 2^j e^r: xh - j ln2_h exact (|.| < 1/2, a multiple of 2^-53)
    const double j = std::nearbyint(xh * inv_ln2);
    const double r = std::fma(-j, ln2_h, xh) + (xl - j * ln2_l);
    const double E = pn_exp_r(r) * pn_pow2(int64_t(j));
    // V = E (1 - y) + (1 / E)(1 + y), y = k / Ch
    const double y = kd / D.Ch;
    const double B = (1.0 / E) * (1.0 + y);
    const double V = std::fma(E, 1.0 - y, B);
    double P = 1.0;
    for (unsigned i = 0; i < hv.count; ++i) {
        const double a = double(hv.angle[i].num), b = double(hv.angle[i].den);
        const double c = 4 * hv.angle[i].num <= hv.angle[i].den ? pn_cos_q(pi_h * (a / b))
                                                                 : pn_sin_q(pi_h * ((b - 2 * a) / (2 * b)));
        P = i ? P * c : c;
    }
    return (D.G[hv.r3][hv.r2] * P) * V;
}

}  // namespace sbn4::partitions::detail
