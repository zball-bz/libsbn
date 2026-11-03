// SPDX-License-Identifier: LGPL-3.0-or-later
// The machine primitives on x86-64 (common/machine.hpp lists them).
#pragma once
#include <cpuid.h>
#include <cstdint>
#include <x86intrin.h>

namespace sbn4::machine {

[[gnu::always_inline]] inline void pause() noexcept { _mm_pause(); }
[[gnu::always_inline]] inline uint64_t cycles() noexcept { return __rdtsc(); }
[[gnu::always_inline]] inline uint32_t fp_control() noexcept { return _mm_getcsr(); }
[[gnu::always_inline]] inline void set_fp_control(uint32_t c) noexcept { _mm_setcsr(c); }
[[gnu::always_inline]] inline unsigned char addc(unsigned char c, uint64_t x, uint64_t y, uint64_t &s) noexcept {
    return _addcarry_u64(c, x, y, reinterpret_cast<unsigned long long *>(&s));
}
[[gnu::always_inline]] inline unsigned char subb(unsigned char b, uint64_t x, uint64_t y, uint64_t &d) noexcept {
    return _subborrow_u64(b, x, y, reinterpret_cast<unsigned long long *>(&d));
}
// MONITORX / MWAITX in user mode (AMD: CPUID 0x80000001 ECX bit 29)
inline bool has_monitorx() noexcept {
    unsigned a, b, c, d;
    if (__get_cpuid_max(0x80000000u, nullptr) < 0x80000001u) return false;
    __cpuid(0x80000001u, a, b, c, d);
    return (c >> 29) & 1;
}
[[gnu::always_inline]] inline uint64_t div_2by1(uint64_t hi, uint64_t lo, uint64_t d, uint64_t &r) noexcept {
    uint64_t q;
    __asm__("divq %4" : "=a"(q), "=d"(r) : "0"(lo), "1"(hi), "r"(d) : "cc");
    return q;
}

}  // namespace sbn4::machine
