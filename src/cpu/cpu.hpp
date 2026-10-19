// SPDX-License-Identifier: LGPL-3.0-or-later
// The explicit CPU check (contract 03). The core never reads CPU features itself;
// the interface layer calls check() once, when it creates a memory region.
// This unit is built for baseline x86-64 so it runs on machines that lack the target.
#pragma once
#include "common/status.hpp"
#include <cstdint>

namespace sbn4::cpu {

// One bit per feature the native build target requires.
enum feature : uint32_t {
    f_bmi2 = 1u << 0,
    f_adx = 1u << 1,
    f_avx2 = 1u << 2,
    f_avx512f = 1u << 3,
    f_avx512bw = 1u << 4,
    f_avx512cd = 1u << 5,
    f_avx512dq = 1u << 6,
    f_avx512vl = 1u << 7,
    f_avx512ifma = 1u << 8,
    f_avx512vbmi = 1u << 9,
    f_avx512vbmi2 = 1u << 10,
    f_avx512vpopcntdq = 1u << 11,
    f_pclmul = 1u << 12,
    f_vpclmulqdq = 1u << 13,
    f_os_avx512_state = 1u << 14,  // XCR0 enables the opmask and ZMM state
};

// The build target's requirement (config/toolchain.json, group "native").
inline constexpr uint32_t native_required =
    f_bmi2 | f_adx | f_avx2 | f_avx512f | f_avx512bw | f_avx512cd | f_avx512dq | f_avx512vl |
    f_avx512ifma | f_avx512vbmi | f_avx512vbmi2 | f_avx512vpopcntdq | f_pclmul | f_vpclmulqdq |
    f_os_avx512_state;

struct description {
    uint32_t features = 0;
};

// Reads CPUID and XCR0. Pure apart from those instructions; stores nothing.
description detect() noexcept;

// ok, or unsupported with about = cpu_feature and value = the lowest missing bit.
status check(const description &) noexcept;

}  // namespace sbn4::cpu
