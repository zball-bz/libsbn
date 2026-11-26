// SPDX-License-Identifier: LGPL-3.0-or-later
// Arbitrary-precision modular arithmetic and number-theoretic primitives (plan layer, contract 01/02/05):
//   - powmod_one, invmod_one, batch_inv_one, crt_one
//   - is_prime_one (Baillie-PSW), is_perfect_power_one
//   - sqrtmod_one, cbrtmod_one, rootmod_one
// All multi-limb arithmetic uses S-tier core/mont (<= 16 limbs), plan::mul/div/sqrt/bdiv/gcd, and optional PQ16
// stored-spectrum REDC for large moduli (>= 384 limbs). Callers use api/mod.hpp; zero heap allocation or TLS.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "nt/factor.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::plan {

// r[0 .. rn) = a^exp mod m for unsigned a, exp, m (top zeros allowed).
// m == 0: unsupported(domain), r untouched. m == 1: rn = 0. exp == 0 (m >= 2): r[0] = 1, rn = 1.
// r has room >= max(stripped_nm, 1) limbs and overlaps none of a, exp, m.
status powmod_one(const exec &e, core::limb *r, size_t &rn, const core::limb *a, size_t na, const core::limb *exp,
                  size_t ne, const core::limb *m, size_t nm, const tuning &tu = default_tuning()) noexcept;

// r[0 .. rn) = a^-1 mod m in [1, m - 1] when gcd(a, m) == 1.
// m == 0: unsupported(domain), r untouched. m == 1: invertible = true, rn = 0.
// Not invertible: invertible = false, rn = 0, r untouched. r has room >= stripped_nm limbs and overlaps neither a nor m.
status invmod_one(const exec &e, core::limb *r, size_t &rn, bool &invertible, const core::limb *a, size_t na,
                  const core::limb *m, size_t nm, const tuning &tu = default_tuning()) noexcept;

// out[i * nm .. (i + 1) * nm) = in[i * nm .. (i + 1) * nm)^-1 mod m for i < count (fixed-stride nm-limb elements
// in [0, m)). out may alias in. m == 0: unsupported(domain). m == 1: all_invertible = true, bad_index = count,
// zeroes out[0 .. count * nm). If any element shares a factor > 1 with m (or is 0 when m > 1), sets
// all_invertible = false, bad_index = first non-invertible index, and writes gcd(in[bad_index], m) to
// factor_out[0 .. *factor_n) when both are non-null (room >= nm limbs), leaving out untouched.
status batch_inv_one(const exec &e, core::limb *out, const core::limb *in, size_t count, const core::limb *m, size_t nm,
                     bool &all_invertible, size_t &bad_index, core::limb *factor_out = nullptr,
                     size_t *factor_n = nullptr, const tuning &tu = default_tuning()) noexcept;

// General two-congruence Chinese Remainder Theorem:
// Solves x == a (mod m) and x == b (mod n) for m, n >= 1 (coprime or not) and signed a, b.
// m == 0 || n == 0: unsupported(domain). If solvable: solvable = true, r[0 .. rn) in [0, lcm(m, n)), and
// M_out[0 .. *Mn) = lcm(m, n) when M_out && Mn. If unsolvable: solvable = false, rn = 0.
// r (and M_out if non-null) each need room >= stripped_nm + stripped_nn limbs and overlap neither inputs nor each other.
status crt_one(const exec &e, core::limb *r, size_t &rn, core::limb *M_out, size_t *Mn, bool &solvable,
               const core::limb *a, size_t na, bool a_neg, const core::limb *m, size_t nm, const core::limb *b,
               size_t nb, bool b_neg, const core::limb *n, size_t nn, const tuning &tu = default_tuning()) noexcept;

// Baillie-PSW primality test for unsigned n (top zeros allowed).
// Delegates n < 2^104 to nt::is_prime_word. Above: trial division 3..317, base-2 SPRP, exact-square rejection, and
// Baillie extra-strong Lucas (Q = 1). Sets *how (if non-null) to proven on deterministic composites/small primes, or
// probable on BPSW probable primes >= psi_13.
status is_prime_one(const exec &e, bool &is_p, nt::proof *how, const core::limb *n, size_t nn,
                    const tuning &tu = default_tuning()) noexcept;

// Exact perfect-power detection: n == b^k for integers b >= 2, k >= 2 (n <= 1 -> is_pp = false).
// When is_pp == true: writes smallest b (stripped, if base && bn; base needs room >= (nn + 1) / 2 limbs) and
// largest k >= 2 (if exp_out).
status is_perfect_power_one(const exec &e, bool &is_pp, core::limb *base, size_t *bn, uint64_t *exp_out,
                            const core::limb *n, size_t nn, const tuning &tu = default_tuning()) noexcept;

// Modular square, cube, and general k-th roots modulo prime p >= 2 (top zeros allowed).
// p < 2, even p > 2, or k == 0: unsupported(domain).
// rootmod_one returns unsupported(size_limit) if gcd(k, p - 1) has a prime factor r > 1000000 with r^2 | (p - 1).
// When solution exists: exists = true, r[0 .. rn) in [0, p); otherwise exists = false, rn = 0.
// r needs room >= stripped_np limbs and overlaps neither a nor p.
status sqrtmod_one(const exec &e, core::limb *r, size_t &rn, bool &exists, const core::limb *a, size_t na,
                   const core::limb *p, size_t np, const tuning &tu = default_tuning()) noexcept;

status cbrtmod_one(const exec &e, core::limb *r, size_t &rn, bool &exists, const core::limb *a, size_t na,
                   const core::limb *p, size_t np, const tuning &tu = default_tuning()) noexcept;

status rootmod_one(const exec &e, core::limb *r, size_t &rn, bool &exists, const core::limb *a, size_t na, uint64_t k,
                   const core::limb *p, size_t np, const tuning &tu = default_tuning()) noexcept;

}  // namespace sbn4::plan
