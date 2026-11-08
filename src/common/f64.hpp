// SPDX-License-Identifier: LGPL-3.0-or-later
// A binary64 held by its bits in plan values (contract 05 "计划的形状", owner 2026-11-07: plans have no padding and
// compare byte for byte; std::has_unique_object_representations is false for a double, true for this). It converts to
// and from double implicitly, so the code reads and writes it as one; its bytes are the double's (0.0 as 0, -0.0 and
// each NaN by their own patterns: a query writes the values it computes, so equal queries give equal bytes).
#pragma once
#include <bit>
#include <cstdint>

namespace sbn4 {

struct f64 {
    uint64_t bits = 0;
    f64() = default;
    constexpr f64(double v) noexcept : bits(std::bit_cast<uint64_t>(v)) {}
    constexpr operator double() const noexcept { return std::bit_cast<double>(bits); }
    constexpr f64 &operator+=(double v) noexcept { return *this = double(*this) + v; }
    constexpr f64 &operator-=(double v) noexcept { return *this = double(*this) - v; }
    constexpr f64 &operator*=(double v) noexcept { return *this = double(*this) * v; }
    constexpr f64 &operator/=(double v) noexcept { return *this = double(*this) / v; }
};
static_assert(sizeof(f64) == 8 && alignof(f64) == 8);

}  // namespace sbn4
