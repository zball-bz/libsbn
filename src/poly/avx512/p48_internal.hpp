// SPDX-License-Identifier: LGPL-3.0-or-later
// Internal bridge between src/poly/avx512/ntt1d_p48.cpp and src/poly/avx512/crt_ifma.cpp.
#pragma once
#include "poly/ntt_port.hpp"

namespace sbn4::poly::avx512_detail {

// CRT hook implementations provided by crt_ifma.cpp.
size_t p48_crt_priv_bytes(uint32_t m, size_t max_D) noexcept;
void p48_crt_init(void *crt_priv, const crt_common &common, frame &persist, frame &scratch) noexcept;
void p48_multi_mod(const void *crt_priv, const void *prime_ctx, uint64_t *const *prime_bufs, uint32_t m,
                   const core::limb *coeffs, size_t count, size_t nm, const exec &e) noexcept;
void p48_explicit_crt(const void *crt_priv, const void *prime_ctx, core::limb *out_coeffs, size_t count, size_t nm,
                      const uint64_t *const *prime_bufs, uint32_t m, const exec &e) noexcept;

extern const u52_planar_hooks k_p48_u52_hooks;

}  // namespace sbn4::poly::avx512_detail
