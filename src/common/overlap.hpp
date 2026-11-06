// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 01 "权限与别名": the aliasing tests the checked build asserts at the entries (SBN4_REQUIRE; release builds
// trust the caller). An output overlaps no input unless the entry allows it in place, and then it starts where that
// input starts; two read-only inputs may overlap.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sbn4 {

// The byte ranges [p, p + pn) and [q, q + qn) share no byte (an empty range shares none).
inline bool disjoint_bytes(const void *p, size_t pn, const void *q, size_t qn) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(p), y = reinterpret_cast<uintptr_t>(q);
    return !pn || !qn || x + pn <= y || y + qn <= x;
}
// The same for limb ranges.
inline bool disjoint_limbs(const uint64_t *p, size_t pn, const uint64_t *q, size_t qn) noexcept {
    return disjoint_bytes(p, pn * 8, q, qn * 8);
}
// In place or apart: r[0 .. n) is a[0 .. n) itself, or shares no limb with it.
inline bool in_place_or_disjoint(const uint64_t *r, const uint64_t *a, size_t n) noexcept {
    return r == a || disjoint_limbs(r, n, a, n);
}

}  // namespace sbn4
