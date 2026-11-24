// SPDX-License-Identifier: LGPL-3.0-or-later
// The helpers of the functions composed of other fp calls (plan/fhyp.cpp: sinh .. atanh; plan/fpow.cpp: root, pow):
// fx values cut and fitted, sums on a grid, the result cut to its grid. Internal to the plan layer.
#pragma once
#include "core/fp/kernel.hpp"
#include "common/status.hpp"
#include "gen/entries.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan::fcomp {

using fp::fx;
using fp::fxr;
using fp::limb;

inline constexpr limb one_limb = 1, two_limb = 2;
inline constexpr fx ONE{&one_limb, 1, 1}, TWO{&two_limb, 1, 1};

inline status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}
inline status size_limit(uint32_t id, int64_t k, int64_t lim) noexcept {
    return status{code::unsupported, subject::size_limit, id, uint64_t(k), uint64_t(lim)};
}
inline status domain() noexcept { return status{code::unsupported, subject::domain, 0, 0, 0}; }
inline fx mag(const fx &a) noexcept { return fx{a.d, a.e, a.ns & ~fp::sign_bit}; }
// dst (n limbs) = a's top n limbs, zeros below where a is shorter: the value a truncated to n limbs (relative B^-(n - 1))
inline fx fit(limb *dst, const fx &a, int64_t n) noexcept {
    const int64_t na = fp::len(a.ns), m = sbn4::algo::min(na, n);
    for (int64_t i = 0; i < n - m; ++i) dst[i] = 0;
    std::memmove(dst + (n - m), a.d + (na - m), size_t(m) * 8);   // (dst may be a's own limbs)
    return fx{dst, a.e, uint64_t(n) | (a.ns & fp::sign_bit)};
}
inline fx of(limb *z, const fxr &r) noexcept { return fx{z, r.e, r.ns}; }
// z = a + b, a - b (sub) dropping the limbs below the grid g (a, b >= 0; a - b >= 0): exact above it
inline fx addg(limb *z, const fx &a, const fx &b, int64_t g, bool sub = false) noexcept {
    const fxr r = sub ? sbn4_fp_sub(z, &a, &b, 64 * g + 1) : sbn4_fp_add(z, &a, &b, 64 * g + 1);
    return of(z, r);
}
// a + b, both positive, to n limbs relative (the grid n + 1 below the larger top, then fitted)
inline fx addn(limb *z, limb *t, const fx &a, const fx &b, int64_t n) noexcept {
    const int64_t top = sbn4::algo::max(a.e, b.e) + 1;
    return fit(t, addg(z, a, b, top - n - 1), n);
}
// z on grid L2 from S (S's limbs from L2 up; half: S / 2), at most k limbs (above: B^k - 1), the sign
inline fxr cut_grid(limb *z, const fx &S, int64_t L2, int64_t k, bool neg, bool half) noexcept {
    const int64_t n = fp::len(S.ns), g0 = S.e - n;
    auto at = [&](int64_t p) -> limb {
        const int64_t i = p - g0;
        return i >= 0 && i < n ? S.d[i] : 0;
    };
    int64_t m = S.e - L2;
    if (m <= 0 || !n) return fxr{0, 0};
    const uint64_t sg = neg ? fp::sign_bit : 0;
    if (m > k + 1) {   // (S's top limb at most one above the need: k + 1 limbs read)
        for (int64_t j = 0; j < k; ++j) z[j] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    limb w[2];
    int64_t top = m;
    while (top > 0) {   // the top nonzero limb of the result
        const int64_t p = L2 + top - 1;
        const limb v = half ? (at(p) >> 1) | (at(p + 1) << 63) : at(p);
        if (v) break;
        --top;
    }
    if (!top) return fxr{0, 0};
    if (top > k) {
        for (int64_t j = 0; j < k; ++j) z[j] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    for (int64_t j = 0; j < top; ++j) {
        const int64_t p = L2 + j;
        w[0] = at(p), w[1] = at(p + 1);
        z[j] = half ? (w[0] >> 1) | (w[1] << 63) : w[0];
    }
    return fxr{L2 + top, uint64_t(top) | sg};
}

}  // namespace sbn4::plan::fcomp
