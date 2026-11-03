// SPDX-License-Identifier: LGPL-3.0-or-later
#include "cpu/cpu.hpp"
#include <cpuid.h>

namespace sbn4::cpu {

namespace {

uint64_t xcr0() noexcept {
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t(hi) << 32) | lo;
}

}  // namespace

description detect() noexcept {
    description d;
    unsigned a, b, c, e;
    if (!__get_cpuid_count(1, 0, &a, &b, &c, &e)) return d;
    const bool osxsave = c & bit_OSXSAVE;
    if (c & bit_PCLMUL) d.features |= f_pclmul;
    if (__get_cpuid_max(0, nullptr) < 7 || !__get_cpuid_count(7, 0, &a, &b, &c, &e)) return d;
    if (b & bit_BMI2) d.features |= f_bmi2;
    if (b & bit_ADX) d.features |= f_adx;
    if (b & bit_AVX2) d.features |= f_avx2;
    if (b & bit_AVX512F) d.features |= f_avx512f;
    if (b & bit_AVX512BW) d.features |= f_avx512bw;
    if (b & bit_AVX512CD) d.features |= f_avx512cd;
    if (b & bit_AVX512DQ) d.features |= f_avx512dq;
    if (b & bit_AVX512VL) d.features |= f_avx512vl;
    if (b & bit_AVX512IFMA) d.features |= f_avx512ifma;
    if (c & bit_AVX512VBMI) d.features |= f_avx512vbmi;
    if (c & bit_AVX512VBMI2) d.features |= f_avx512vbmi2;
    if (c & bit_AVX512VPOPCNTDQ) d.features |= f_avx512vpopcntdq;
    if (c & bit_VPCLMULQDQ) d.features |= f_vpclmulqdq;
    // SSE, AVX, opmask, ZMM_Hi256 and Hi16_ZMM state (XCR0 bits 1, 2, 5, 6, 7).
    if (osxsave && (xcr0() & 0xe6) == 0xe6) d.features |= f_os_avx512_state;
    return d;
}

status check(const description &d) noexcept {
    const uint32_t missing = native_required & ~d.features;
    if (!missing) return ok_status();
    status s;
    s.c = code::unsupported;
    s.about = subject::cpu_feature;
    s.value = missing & -missing;
    return s;
}

}  // namespace sbn4::cpu
