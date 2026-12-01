// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified coarse-grained NTT / CRT-NTT backend port interface for sbn4::poly.
//
// Design:
//   - Coarse-grained dispatch (once per polynomial transform / CRT batch, never per butterfly).
//   - Minimal mandatory core (query, init_primes, forward, pointwise_mul, inverse) + capability
//     bitmask and optional hooks (TFT, pointwise_fma, specialized Multi-Mod / Explicit CRT).
//   - Opaque spectrum buffers: each backend owns its frequency-domain memory format (uint64_t,
//     packed 6B, FP64 double, Montgomery uint64_t, etc.); upper poly algorithms never inspect it.
//   - Prime-width-agnostic algebraic CRT precomputation (works for p48, p50, p62, etc.).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "poly/ring.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::poly {

enum class ntt_cap : uint32_t {
    none            = 0,
    tft             = 1u << 0,  // native truncated Fourier transform (arbitrary length without 2x jump)
    mulmid_native   = 1u << 1,  // native cyclic/transposed middle product
    stored_spectrum = 1u << 2,  // persistent forward spectrum reuse across ops
    fuse_crt_scale  = 1u << 3,  // INTT folds extra_scale (= M_r^-1 mod p_r) into final pass
    custom_crt      = 1u << 4,  // specialized vectorized Multi-Mod + Explicit CRT hooks
    pointwise_fma   = 1u << 5,  // dst += a * b in spectrum domain
    team_parallel   = 1u << 6,  // backend handles exec.team internally
    direct_single   = 1u << 7,  // single-word NTT-friendly prime can skip CRT
};

constexpr bool has_cap(uint32_t caps, ntt_cap c) noexcept { return (caps & uint32_t(c)) != 0; }

struct ntt_port_info {
    const char *name;
    uint8_t prime_bits;        // effective bits per prime (e.g. 48, 50, 62)
    uint8_t max_log2_len;      // minimum 2-adicity across the prime bank (e.g. 24)
    uint16_t max_primes;       // prime bank capacity (e.g. 64)
    uint32_t caps;             // bitmask of ntt_cap
    const uint64_t *primes;    // prime bank of length max_primes
};

struct ntt_req {
    uint32_t num_primes = 0;   // m <= info.max_primes
    size_t max_len = 0;        // maximum transform length (power of 2, or TFT target)
    bool want_tft = false;
};

struct ntt_layout {
    size_t prime_ctx_bytes = 0;    // persistent per-prime contexts + twiddle towers
    size_t crt_priv_bytes = 0;     // backend-private CRT LUT (0 if using generic CRT)
    size_t spec_slot_bytes = 0;    // bytes for ONE prime's spectrum of length max_len (64B aligned)
    size_t scratch_bytes = 0;      // temporary scratch needed during init_primes / transform
};

// Prime-width-agnostic algebraic CRT precomputation for a fixed modulus N and prime set p[0..m).
// All pointers live in caller's persistent frame.
struct crt_common {
    const mod_ring *ring = nullptr;
    uint32_t m = 0;
    const uint64_t *primes = nullptr;   // points to port.info.primes
    uint64_t *m_r_inv = nullptr;        // [m]: M_r^-1 mod p_r
    uint64_t *recip64 = nullptr;        // [m]: normalized floor(2^(64 + h_r - 1) / p_r)
    uint8_t *recip_shift = nullptr;     // [m]: h_r - 1 (bit_width(p_r) - 1)
    core::limb *alpha = nullptr;        // [m * nm]: (M_r * scale) mod N (scale = R^-1 if mont_domain else 1)
    core::limb *mu_neg = nullptr;       // [nm]: (-M * scale) mod N in [0, N)
    core::limb *r_inv_mod_n = nullptr;  // [nm]: R^-1 mod N when mont_domain && nm > 16 (else nullptr)
};

// Per-modulus precomputation for compile-time bucketed u52x8 polynomial basecase (odd N, 2 <= nm <= 16).
// Stored directly inside poly_mod_ctx (344 bytes); eliminates per-call R_52 doubling and wide_setup_same.
struct u52_mod_precomp {
    uint64_t n[20]{};       // N in radix 2^52 (length bucket)
    uint64_t scale[20]{};   // R_52^2 mod N (std) or R_52^2 * R_64^-1 mod N (mont_domain), length bucket
    uint64_t n0inv = 0;     // (-N[0])^-1 mod 2^52
    uint32_t headroom = 0;  // floor(2^(52*bucket) / 2^bitlen_N) >= 4
    uint8_t bucket = 0;     // 0 if unsupported; else in {3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20}
};

// Single-source scratch byte quote for u52_planar_hooks::mul_window_aos.
inline size_t u52_window_scratch_bytes(const u52_mod_precomp &u52, size_t na, size_t nb, size_t out_len) noexcept {
    if (u52.bucket == 0) return 0;
    const size_t D = u52.bucket;
    const size_t s = na < nb ? na : nb;
    const size_t L = na < nb ? nb : na;
    const size_t a_stride = (s + 7) & ~size_t(7);
    const size_t b_stride = (L + 23) & ~size_t(7);
    const size_t o_stride = (out_len + 7) & ~size_t(7);
    size_t bytes = take_bytes(D * a_stride * sizeof(uint64_t)) + take_bytes(D * b_stride * sizeof(uint64_t)) +
                   take_bytes(D * o_stride * sizeof(uint64_t));
    if (D >= 12) {
        const size_t K = D / 2;
        bytes += take_bytes(K * a_stride * sizeof(uint64_t)) + take_bytes(K * b_stride * sizeof(uint64_t)) +
                 take_bytes(a_stride * sizeof(uint64_t)) + take_bytes(b_stride * sizeof(uint64_t));
    }
    return bytes + 256;
}

// Optional u52 planar fast-path hooks exposed by AVX-512 IFMA backend for small/medium poly ops
// and batch-8 subproduct tree bottom levels (nullptr on non-AVX-512 backends).
struct u52_planar_hooks {
    // End-to-end AoS-to-AoS delayed-REDC u52x8 convolution window (natively alias-safe for r == a || r == b):
    // Computes coefficients [c_lo .. c_lo + out_len) of a * b mod N using compile-time bucketed
    // u52x8 Schoolbook (bucket <= 10) or Linearly-Amortized Limb-Karatsuba (bucket >= 12).
    void (*mul_window_aos)(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb, size_t c_lo,
                           size_t out_len, size_t nm, const u52_mod_precomp &u52, frame &scratch) noexcept;
    // Batch-8 inter-poly bottom levels of subproduct tree via ring8_wide<D, false>:
    // Given 8 * leaf_deg roots (in ctx's domain, AoS limbs), computes 8 monic polynomials of degree
    // `leaf_deg` (leaf_deg in {2, 4, 8, 16}) and writes their low `leaf_deg` coefficients to AoS limbs.
    void (*batch8_product_roots)(core::limb *out_8polys, const core::limb *roots, size_t leaf_deg,
                                 const mod_ring &ring, frame &scratch) noexcept;
};

struct ntt_port {
    ntt_port_info info;

    // ---- Mandatory core ----
    status (*query)(const ntt_req &req, ntt_layout &out) noexcept;
    void (*init_primes)(void *prime_ctx, uint32_t m, size_t max_len, frame &scratch) noexcept;

    // Power-of-2 forward / pointwise_mul / inverse on prime index `p_idx` (length `len` is power of 2).
    // `forward`: canonical [0, p) uint64_t -> opaque spectrum `spec_out`.
    // `inverse`: opaque spectrum `spec_in` (may be clobbered) -> canonical [0, p) uint64_t,
    //            multiplied by `extra_scale mod p` (when fuse_crt_scale is set; else pass 1).
    void (*forward)(const void *prime_ctx, uint32_t p_idx, void *spec_out, const uint64_t *in, size_t len,
                    const exec &e) noexcept;
    void (*pointwise_mul)(const void *prime_ctx, uint32_t p_idx, void *spec_dst, const void *spec_a,
                          const void *spec_b, size_t len) noexcept;
    void (*inverse)(const void *prime_ctx, uint32_t p_idx, uint64_t *out, void *spec_in, size_t len,
                    uint64_t extra_scale, const exec &e) noexcept;

    // ---- Optional accelerated hooks (nullptr => unified facade synthesizes automatically) ----
    // Truncated forward/inverse: in_len non-zero inputs -> out_len spectrum points (rounded up by port).
    size_t (*tft_round_len)(size_t target_len) noexcept;
    void (*tft_forward)(const void *prime_ctx, uint32_t p_idx, void *spec_out, const uint64_t *in, size_t in_len,
                        size_t out_len, const exec &e) noexcept;
    void (*tft_inverse)(const void *prime_ctx, uint32_t p_idx, uint64_t *out, void *spec_in, size_t len,
                        uint64_t extra_scale, const exec &e) noexcept;

    void (*pointwise_fma)(const void *prime_ctx, uint32_t p_idx, void *spec_acc, const void *spec_a,
                          const void *spec_b, size_t len) noexcept;

    // Specialized Multi-Mod + Explicit CRT hooks.
    void (*crt_init)(void *crt_priv, const crt_common &common, frame &persist, frame &scratch) noexcept;
    void (*multi_mod)(const void *crt_priv, const void *prime_ctx, uint64_t *const *prime_bufs, uint32_t m,
                      const core::limb *coeffs, size_t count, size_t nm, const exec &e) noexcept;
    void (*explicit_crt)(const void *crt_priv, const void *prime_ctx, core::limb *out_coeffs, size_t count, size_t nm,
                         const uint64_t *const *prime_bufs, uint32_t m, const exec &e) noexcept;

    const u52_planar_hooks *u52_hooks;
};

// Registered built-in ports.
const ntt_port &ntt_port_portable() noexcept;
const ntt_port &ntt_port_p48_ifma() noexcept;

// Compute minimum prime count m from port.info.primes such that prod(p[0..m)) > 16 * max_terms * N^2.
// Returns 0 if port.info.max_primes is insufficient.
uint32_t crt_primes_needed(const ntt_port &port, size_t mod_bits, size_t max_terms) noexcept;

// Select best available port for (mod_bits, max_len), honoring optional `forced` override.
// Returns nullptr if no registered port has enough primes or 2-adicity (caller falls back to KS2).
const ntt_port *select_ntt_port(size_t mod_bits, size_t max_len, const ntt_port *forced = nullptr) noexcept;

// Shared algebraic CRT sizing and setup (works for any port / prime width).
size_t crt_common_bytes(uint32_t m, size_t nm) noexcept;
size_t crt_common_scratch_bytes(uint32_t m, size_t nm) noexcept;
void crt_common_init(crt_common &out, const mod_ring &ring, const ntt_port &port, uint32_t m, frame &persist,
                     const exec &e) noexcept;

// Generic prime-width-agnostic Multi-Mod and Explicit CRT (64-bit fixed-point quotient, exact for any p < 2^63).
void generic_multi_mod(const crt_common &cc, uint64_t *const *prime_bufs, const core::limb *coeffs, size_t count,
                       const exec &e) noexcept;
void generic_explicit_crt(const crt_common &cc, core::limb *out_coeffs, size_t count,
                          const uint64_t *const *prime_bufs, const exec &e) noexcept;

}  // namespace sbn4::poly
