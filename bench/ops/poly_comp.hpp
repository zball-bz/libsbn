#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later
// FLINT 3.7.0-dev polynomial wrappers (nmod_poly for 64-bit, fmpz_mod_poly for multi-limb) for bench/ops/poly.cpp.
// Compiled in its own translation unit with FLINT/GMP include roots (config/bench.json). All contexts, polynomials,
// point vectors, and precomputed subproduct trees are initialized outside timing.
#include <cstddef>
#include <cstdint>

namespace perf {

enum class PolyOpKind { mul, inv, roots, eval, eval_precomp };

struct FlintPolySlot {
    void *opaque = nullptr;
    FlintPolySlot(size_t nm, size_t n, PolyOpKind kind);
    ~FlintPolySlot();
    FlintPolySlot(const FlintPolySlot &) = delete;
    FlintPolySlot &operator=(const FlintPolySlot &) = delete;
    FlintPolySlot(FlintPolySlot &&o) noexcept : opaque(o.opaque) { o.opaque = nullptr; }
    FlintPolySlot &operator=(FlintPolySlot &&) = delete;
};

// Preload modulus, input polynomials / roots (and build subproduct tree for eval_precomp) outside timing.
void flint_poly_set(FlintPolySlot &s, const uint64_t *mod, size_t nm, const uint64_t *a, size_t na,
                    const uint64_t *b, size_t nb, const uint64_t *roots, size_t nroots);

void flint_poly_poison(FlintPolySlot &s);

// Export output polynomial or evaluated values to flat [len * nm] limbs outside timing for uniform verification.
void flint_poly_export_poly(const FlintPolySlot &s, uint64_t *out, size_t len, size_t nm);
void flint_poly_export_vals(const FlintPolySlot &s, uint64_t *out, size_t len, size_t nm);

// Timed single-call kernels.
void flint_poly_run_mul(FlintPolySlot &s);
void flint_poly_run_inv(FlintPolySlot &s);
void flint_poly_run_roots(FlintPolySlot &s);
void flint_poly_run_eval(FlintPolySlot &s);
void flint_poly_run_eval_precomp(FlintPolySlot &s);

const char *flint_poly_version_string();

}  // namespace perf
