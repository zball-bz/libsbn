// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 05 "计划的形状": an operation plan is a fixed-size typed value of at most 256 bytes (one operation) or 512
// (a composite; owner 2026-11-07: the bounds raised to the measured plans, the polynomial sieve's own stated bound),
// trivially copyable and without padding (std::has_unique_object_representations: two plans of one query compare and
// hash byte for byte, contract 02 "纯查询"; doubles in plans as common/f64.hpp). Each plan states its class next to its
// definition. The series' and constants' plans are job plans (contract 05 "计划值：两种"; contract 07 sets their shape):
// no class bound yet, asserted at their size (a change must restate it), the same copy and padding rules.
#pragma once
#include <cstddef>
#include <type_traits>

namespace sbn4 {
inline constexpr size_t plan_bytes_single = 256, plan_bytes_composite = 512;
inline constexpr size_t plan_bytes_poly_sieve = 1280;   // its forms' coefficients and bounds (1160 B, 2026-11-07)
}

#define SBN4_PLAN_SHAPE(T, bound)                                                                                     \
    static_assert(sizeof(T) <= (bound), #T ": contract 05: larger than its plan class allows");                      \
    static_assert(std::is_trivially_copyable_v<T>, #T ": contract 05: a plan is trivially copyable");               \
    static_assert(std::has_unique_object_representations_v<T>, #T ": contract 05: a plan has no padding")
// A job plan (contract 07 to shape): its size stated where it is defined
#define SBN4_JOB_PLAN_SHAPE(T, bytes)                                                                                 \
    static_assert(sizeof(T) == (bytes), #T ": a job plan's size changed: restate it (contract 05, 07)");            \
    static_assert(std::is_trivially_copyable_v<T>, #T ": contract 05: a plan is trivially copyable");               \
    static_assert(std::has_unique_object_representations_v<T>, #T ": contract 05: a plan has no padding")
