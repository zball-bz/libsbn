// SPDX-License-Identifier: LGPL-3.0-or-later
// Univariate modular polynomial arithmetic over (Z / N Z)[x] (composite or prime N >= 2).
// Zero heap allocation, zero TLS; all persistent tables, subproduct trees, and scratch live in
// caller-owned frames. Public callers use api/poly.hpp (sbn4::poly_*).
//
// Coefficient storage: flat fixed-stride arrays of core::limb, coeff i at ptr + i * nm (in [0, N)).
// Optional Montgomery domain (mont_domain = true for odd N) eliminates to/from overhead in ECM/EECM.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "plan/tuning.hpp"
#include "poly/ntt_port.hpp"
#include "poly/ring.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::poly {

// Reusable per-modulus context backed by caller's persistent frame.
struct poly_mod_ctx {
    mod_ring ring{};
    u52_mod_precomp u52{};
    const ntt_port *port = nullptr;
    uint32_t crt_primes = 0;
    size_t max_ntt_len = 0;
    crt_common crt{};
    void *prime_ctx = nullptr;
    void *crt_priv = nullptr;
    ntt_layout ntt_lay{};
    core::limb *one_domain = nullptr;   // [nm]: 1 (standard) or R mod N (mont_domain)
    bool use_ks_only = false;           // true when N exceeds port CRT capacity (e.g. > 1520 bits)
};

// Reusable subproduct tree for monic roots P_{l,j}(x) = prod (x - r_i) over (Z / N Z)[x].
// Stored flat level-by-level in caller's persistent frame (monic leading 1 is implicit in low-coeff slices,
// except the root polynomial where callers can read the full (count + 1) coefficients via root()).
struct poly_product_tree {
    size_t count = 0;         // number of points/roots
    size_t nm = 0;            // limbs per coefficient
    unsigned levels = 0;      // number of tree levels (level 0 = leaves, level levels-1 = root)
    // Node storage: flat buffer of polynomials. Each node at (level, idx) has degree deg(level, idx)
    // and stores (deg + 1) coefficients (explicit leading 1 for direct use with mul / mulmid / inv_series).
    core::limb *nodes = nullptr;
    core::limb *inv_root = nullptr; // [count * nm]: precomputed inv_series(P_root^rev, count) for O(1)-overhead BLS eval!
    size_t *level_off = nullptr;   // [levels]: limb offset of level l inside `nodes`
    size_t *node_off = nullptr;    // [total_nodes + 1]: coefficient offset of node inside `nodes`
    size_t *node_deg = nullptr;    // [total_nodes]: degree of each node
    size_t *level_nodes = nullptr; // [levels + 1]: starting node index of each level
    size_t total_nodes = 0;
};

// ---- Context lifecycle ----
// Single-source persistent and temporary byte quotes for initializing poly_mod_ctx for modulus of `nm`
// limbs (exact bit-width `mod_bits`, or 64*nm upper bound) and transforms up to `max_poly_len` outputs.
status poly_ctx_bytes(size_t nm, size_t max_poly_len, size_t &persist_bytes, size_t &scratch_bytes,
                      const ntt_port *forced_port = nullptr) noexcept;

// Initialize `ctx` for modulus `m[0..nm)` (normalized: m[nm-1] != 0, m >= 2).
// Allocates persistent tables from `persist` (not rewound); uses `e.stack` for temporary setup (rewound).
// `mont_domain`: if true and m is odd, polynomial coefficients live in R_64-Montgomery domain.
status poly_ctx_init(poly_mod_ctx &ctx, frame &persist, const exec &e, const core::limb *m, size_t nm,
                     size_t max_poly_len, bool mont_domain = false, const ntt_port *forced_port = nullptr) noexcept;

// ---- Scratch queries (single-source upper bounds for e.stack) ----
size_t poly_mul_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb,
                      const plan::tuning &tu = plan::default_tuning()) noexcept;
size_t poly_mulmid_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb,
                         const plan::tuning &tu = plan::default_tuning()) noexcept;
size_t poly_inv_series_bytes(const poly_mod_ctx &ctx, size_t n,
                             const plan::tuning &tu = plan::default_tuning()) noexcept;
size_t poly_divrem_monic_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb,
                               const plan::tuning &tu = plan::default_tuning()) noexcept;
size_t poly_product_roots_bytes(const poly_mod_ctx &ctx, size_t count,
                                const plan::tuning &tu = plan::default_tuning()) noexcept;
size_t poly_tree_persist_bytes(const poly_mod_ctx &ctx, size_t count) noexcept;
size_t poly_tree_build_bytes(const poly_mod_ctx &ctx, size_t count,
                             const plan::tuning &tu = plan::default_tuning()) noexcept;
size_t poly_eval_multipoint_bytes(const poly_mod_ctx &ctx, size_t f_len, size_t npts,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept;

// ---- Core polynomial arithmetic over (Z / N Z)[x] ----

// r[0 .. (na + nb - 1) * nm) = a * b mod N. r may alias a or b.
status poly_mul(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                const core::limb *b, size_t nb, const plan::tuning &tu = plan::default_tuning()) noexcept;

// r[0 .. (2 * na - 1) * nm) = a^2 mod N. r may alias a.
status poly_sqr(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                const plan::tuning &tu = plan::default_tuning()) noexcept;

// Middle product (na >= nb >= 1): r[0 .. (na - nb + 1) * nm) = coefficients [nb - 1 .. na - 1] of a * b mod N.
// r may alias a or b.
status poly_mulmid(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                   const core::limb *b, size_t nb, const plan::tuning &tu = plan::default_tuning()) noexcept;

// Truncated power-series inverse: r[0 .. n * nm) = f(x)^(-1) mod x^n over (Z / N Z)[x].
// Requires f[0] == 1 (in ctx's domain; always satisfied for reversed monic polynomials, zero coefficient inversions!).
status poly_inv_series(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *f, size_t nf, size_t n,
                       const plan::tuning &tu = plan::default_tuning()) noexcept;

// Division with remainder by a monic divisor b of length nb (degree nb - 1, b[nb - 1] == 1 in ctx's domain).
// When na >= nb: q receives (na - nb + 1) coeffs (may be nullptr if only remainder wanted), rem receives (nb - 1) coeffs.
// When na < nb: rem receives a zero-padded to (nb - 1) coeffs. Zero coefficient inversions!
status poly_divrem_monic(const poly_mod_ctx &ctx, const exec &e, core::limb *q, core::limb *rem, const core::limb *a,
                         size_t na, const core::limb *b, size_t nb,
                         const plan::tuning &tu = plan::default_tuning()) noexcept;

status poly_rem_monic(const poly_mod_ctx &ctx, const exec &e, core::limb *rem, const core::limb *a, size_t na,
                      const core::limb *b, size_t nb, const plan::tuning &tu = plan::default_tuning()) noexcept;

// ---- Subproduct tree & Bostan-Lecerf-Schost (Tellegen) multipoint evaluation ----

// Compute monic polynomial out[0 .. (count + 1) * nm) = prod_{i=0}^{count-1} (x - roots[i]) mod N.
status poly_product_roots(const poly_mod_ctx &ctx, const exec &e, core::limb *out, const core::limb *roots,
                          size_t count, const plan::tuning &tu = plan::default_tuning()) noexcept;

// Build persistent subproduct tree for `roots[0 .. count * nm)` inside `persist`.
status poly_product_tree_build(const poly_mod_ctx &ctx, frame &persist, const exec &e, poly_product_tree &tree,
                               const core::limb *roots, size_t count,
                               const plan::tuning &tu = plan::default_tuning()) noexcept;

// Fast multipoint evaluation using a prebuilt subproduct tree (reusable across multiple F!).
// Evaluates f[0 .. f_len * nm) at every root of `tree` into `out_vals[0 .. tree.count * nm)`.
status poly_eval_multipoint_tree(const poly_mod_ctx &ctx, const exec &e, core::limb *out_vals, const core::limb *f,
                                 size_t f_len, const poly_product_tree &tree,
                                 const plan::tuning &tu = plan::default_tuning()) noexcept;

// One-shot fast multipoint evaluation: builds temporary tree in `e.stack` and evaluates f at `points[0..npts*nm)`.
status poly_eval_multipoint(const poly_mod_ctx &ctx, const exec &e, core::limb *out_vals, const core::limb *f,
                            size_t f_len, const core::limb *points, size_t npts,
                            const plan::tuning &tu = plan::default_tuning()) noexcept;

// ECM / EECM Stage 2 helper: computes acc_out[0..nm) = prod_{j=0}^{tree.count-1} f(point_j) mod N directly.
status poly_eval_product_tree(const poly_mod_ctx &ctx, const exec &e, core::limb *acc_out, const core::limb *f,
                              size_t f_len, const poly_product_tree &tree,
                              const plan::tuning &tu = plan::default_tuning()) noexcept;

// Internal paired middle product (shares forward NTT of `a` across both `b1` and `b2` in BLS multipoint walk).
size_t poly_mulmid_pair_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb1, size_t nb2,
                              const plan::tuning &tu = plan::default_tuning()) noexcept;
status poly_mulmid_pair(const poly_mod_ctx &ctx, const exec &e, core::limb *r1, core::limb *r2, const core::limb *a,
                        size_t na, const core::limb *b1, size_t nb1, const core::limb *b2, size_t nb2,
                        const plan::tuning &tu = plan::default_tuning()) noexcept;

// Internal small/KS kernels (called by ops.cpp).
void mul_small_dispatch(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                        const core::limb *b, size_t nb) noexcept;
void mulmid_small_dispatch(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                           const core::limb *b, size_t nb) noexcept;
size_t mul_small_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb) noexcept;

size_t mul_ks_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept;
size_t mulmid_ks_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept;
status mul_ks_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                   const core::limb *b, size_t nb, const plan::tuning &tu) noexcept;
status mulmid_ks_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                      const core::limb *b, size_t nb, const plan::tuning &tu) noexcept;

}  // namespace sbn4::poly
