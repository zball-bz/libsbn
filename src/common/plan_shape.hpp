// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 05 "计划的形状": an operation plan is a fixed-size typed value of at most 128 bytes (one operation) or 256
// (a composite), trivially copyable and without padding (std::has_unique_object_representations: two plans of one query
// compare and hash byte for byte, contract 02 "纯查询"). Each plan states its class next to its definition.
#pragma once
#include <cstddef>
#include <type_traits>

namespace sbn4 {
inline constexpr size_t plan_bytes_single = 128, plan_bytes_composite = 256;
}

#define SBN4_PLAN_SHAPE(T, bound)                                                                                     \
    static_assert(sizeof(T) <= (bound), #T ": contract 05: larger than its plan class allows");                      \
    static_assert(std::is_trivially_copyable_v<T>, #T ": contract 05: a plan is trivially copyable");               \
    static_assert(std::has_unique_object_representations_v<T>, #T ": contract 05: a plan has no padding")
