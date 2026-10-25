// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp kernels (contract 04 "fp", contract 03's S tier; ported from libsbn v3-u52 src/fp/kernel.hpp,
// docs/design/fp-port.md): limb-aligned numbers with an absolute error bound.
//
// A number x = (d, e, ns): n = ns & ~sign_bit limbs d[0..n), sign s = ns >> 63, value (-1)^s * sum d[i] * 2^(64 (e - n + i)).
// n = 0 is zero; otherwise d[n-1] != 0. The grid of x is g = e - n (its lowest limb has unit 2^(64 g)).
//
// Every kernel promises |result - exact| < 2^leps for exact, normalized, nonzero inputs and nothing else (no rounding
// mode, no inexact flag); results may differ between paths, builds and versions within the bound. Output: z[0..n_z)
// normalized (n_z = 0: e = ns = 0); the kernel may write z[0..need) as workspace. z must not overlap the inputs. Ranges
// (contract 04): |e| <= 2^55, n <= 2^55, |leps| <= 2^61; the ball layer keeps them, checked builds assert them. The
// entries' bounds as data: spec/entries.json (fp_add, fp_sub, ...).
#pragma once
#include "common/check.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::fp {

using limb = uint64_t;
struct fx {
    const limb *d;
    int64_t e;
    uint64_t ns;
};
struct fxr {
    int64_t e;
    uint64_t ns;
};

inline constexpr uint64_t sign_bit = uint64_t(1) << 63;
inline constexpr int64_t max_length = int64_t(1) << 55, max_exponent = int64_t(1) << 55, max_leps = int64_t(1) << 61;
constexpr int64_t len(uint64_t ns) noexcept { return int64_t(ns & ~sign_bit); }

// add / sub output capacity in limbs: max(ea, eb) + 1 - max(min(ga, gb), L1), L1 = floor((leps - 1) / 64).
constexpr int64_t addsub_need(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t ga = a.e - len(a.ns), gb = b.e - len(b.ns), l1 = (leps - 1) >> 6;
    int64_t lo = ga < gb ? ga : gb;
    if (l1 > lo) lo = l1;
    const int64_t top = (a.e > b.e ? a.e : b.e) + 1;
    return top > lo ? top - lo : 0;
}
// add / sub exactness (contract 04, O(1)): the kernel drops the limbs below max(min(ga, gb), L) with L = floor((leps -
// 1 + sigma) / 64), sigma = 1 for opposite effective signs, else 0 (docs/proofs/fp-addsub.md); for either sign no limb
// is dropped, and the result is exact, when floor(leps / 64) <= min(ga, gb).
constexpr bool addsub_exact(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t ga = a.e - len(a.ns), gb = b.e - len(b.ns);
    return (leps >> 6) <= (ga < gb ? ga : gb);
}

}  // namespace sbn4::fp

extern "C" {
sbn4::fp::fxr sbn4_fp_add(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sub(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
}

namespace sbn4::fp {

namespace detail {
// An input of every kernel: normalized, nonzero, within contract 04's ranges.
constexpr bool valid(const fx &x) noexcept {
    const int64_t n = len(x.ns);
    return n >= 1 && n <= max_length && x.d[n - 1] != 0 && x.e <= max_exponent && x.e >= -max_exponent;
}
// z[0 .. need) and x's limbs do not overlap.
inline bool disjoint(const limb *z, int64_t need, const fx &x) noexcept {
    return z + need <= x.d || x.d + len(x.ns) <= z;
}
}  // namespace detail

// z = a + b, z = a - b within 2^leps (x86_64/addsub.S); z has room for addsub_need(a, b, leps) limbs.
inline fxr add(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp add: inputs and leps");
    SBN4_REQUIRE(detail::disjoint(z, addsub_need(a, b, leps), a) && detail::disjoint(z, addsub_need(a, b, leps), b),
                 "fp add: z disjoint from the inputs");
    return sbn4_fp_add(z, &a, &b, leps);
}
inline fxr sub(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp sub: inputs and leps");
    SBN4_REQUIRE(detail::disjoint(z, addsub_need(a, b, leps), a) && detail::disjoint(z, addsub_need(a, b, leps), b),
                 "fp sub: z disjoint from the inputs");
    return sbn4_fp_sub(z, &a, &b, leps);
}

}  // namespace sbn4::fp
