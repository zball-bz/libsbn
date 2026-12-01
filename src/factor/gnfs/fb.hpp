// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS factor base (rational & algebraic primes, projective ideals, exact Hensel bad-ideal trees,
// free relations, 40 quadratic characters) and canonical 64-bit ideal ID encoding.
// Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "factor/gnfs/poly.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

// ============================================================================
// Canonical 64-bit Ideal ID Encoding (bijective for all primes p < 2^31)
// ============================================================================
inline constexpr uint64_t kIdealKindShift = 62u;
inline constexpr uint64_t kIdealRatPrime = 0ull << kIdealKindShift;   // low 62 bits = p
inline constexpr uint64_t kIdealAlgAffine = 1ull << kIdealKindShift;  // bits 31..61 = p, bits 0..30 = r
inline constexpr uint64_t kIdealAlgProj = 2ull << kIdealKindShift;    // low 62 bits = p (p | c_d)
inline constexpr uint64_t kIdealSpecial = 3ull << kIdealKindShift;    // low 62 bits = special / bad-ideal col tag

inline constexpr uint64_t kColRatSign = kIdealSpecial | 0ull;     // sign (-1) of G(a, b)
inline constexpr uint64_t kColAlgSign = kIdealSpecial | 1ull;     // sign (-1) of F(a, b)
inline constexpr uint64_t kColNormParity = kIdealSpecial | 2ull;  // 1 on every normal (a,b) rel, 0 on free rels
inline constexpr uint64_t kColBadBase = kIdealSpecial | 16ull;    // exact bad-ideal Hensel columns

inline constexpr uint64_t make_rat_ideal(uint64_t p) noexcept { return kIdealRatPrime | p; }
inline constexpr uint64_t make_alg_affine_ideal(uint64_t p, uint64_t r) noexcept {
    return kIdealAlgAffine | (p << 31u) | r;
}
inline constexpr uint64_t make_alg_proj_ideal(uint64_t p) noexcept { return kIdealAlgProj | p; }
inline constexpr uint64_t make_bad_col(uint32_t col_idx) noexcept { return kColBadBase + uint64_t(col_idx); }

// Number of quadratic character columns (packed directly into gf2_matrix::dense_cols!).
// 40 quadratic characters => false-square probability 2^-40 < 10^-12, while leaving 24 dense slots
// for the 24 heaviest FB/sign/parity rows!
inline constexpr uint32_t kNumQC = 40u;

// Factor base entry on one side:
//   p    : prime <= lim
//   r    : root in [0, p), OR r == p for projective ideal (p | g1 on rat side, p | c_d on alg side)
//   logp : quantized log2(p) * log_scale
//   flags: bit 0 = is_bad_root (belongs to a Hensel bad-ideal prime/root)
struct fb_entry {
    uint32_t p;
    uint32_t r;
    uint8_t logp;
    uint8_t flags;
    uint16_t pad;
};

// Free relation: prime p <= min(lim0, lim1) splitting completely into deg distinct simple roots mod p.
struct free_relation {
    uint32_t p;
    uint32_t roots[kMaxDegree];
};

// Quadratic character prime ideal (q, s) on algebraic side with q > 2^32 (guaranteed coprime to all relations!).
// s_hat = (c_d * s) mod q, so the character of (c_d * a - b * alpha_hat) is jacobi((c_d * a - b * s_hat) mod q, q).
struct qc_entry {
    uint64_t q;
    uint64_t s_hat;
    uint64_t cd_mod_q;
};

// Exact Hensel branching node for a ramified / bad algebraic prime p (where f(r) == f'(r) == 0 mod p,
// or projective p | gcd(c_d, c_{d-1})).
// Every (a, b) hitting a bad root descends this tiny finite tree using u = a/b mod p^k (or b/a mod p^k for projective).
inline constexpr uint32_t kMaxBadPrimes = 64u;
inline constexpr uint32_t kMaxBadNodes = 2048u;
inline constexpr uint32_t kMaxBadDepth = 7u;

struct bad_hensel_node {
    uint64_t residue;      // residue r in [0, p^depth)
    uint32_t parent;       // parent node index (0xFFFFFFFF for root of this bad tree)
    uint32_t first_child;  // index of first child node (0xFFFFFFFF if leaf)
    uint32_t next_sibling; // sibling linked list
    uint32_t col_var;      // variable-exponent column index (for simple leaf: emitted with v_p(F) & 1), else UINT32_MAX
    uint32_t col_const;    // constant-shift column index (emitted with parity 1), or UINT32_MAX
    uint8_t depth;         // 1 .. kMaxBadDepth
    uint8_t is_simple;     // 1 = unique simple degree-1 root in this congruence class
    uint8_t is_dead_else;  // 1 = catches any non-matching child residue at this node
    uint8_t pad;
};

struct bad_prime_root {
    uint32_t p;
    uint32_t r0;           // r0 < p for affine repeated root; r0 == p for projective bad root (p | gcd(c_d, c_{d-1}))
    uint32_t root_node;    // index into fb.bad_nodes
    uint8_t max_depth;
    uint8_t pad[3];
};

// Complete GNFS factor base + free relations + quadratic characters + exact bad-ideal trees.
struct gnfs_fb {
    uint32_t lim0 = 0;
    uint32_t lim1 = 0;
    float log_scale0 = 1.0f;
    float log_scale1 = 1.0f;

    // Rational side (side 0), sorted ascending by p
    fb_entry *rat = nullptr;
    uint32_t rat_count = 0;
    uint32_t rat_small_end = 0;  // entries [0..rat_small_end) have p < small_bound

    // Algebraic side (side 1), sorted ascending by (p, r)
    fb_entry *alg = nullptr;
    uint32_t alg_count = 0;
    uint32_t alg_small_end = 0;

    // Free relations (allocated in persist frame)
    free_relation *free_rels = nullptr;
    uint32_t free_count = 0;

    // Quadratic characters
    qc_entry qc[kNumQC]{};
    uint32_t qc_count = 0;

    // Exact bad-ideal Hensel trees (for small ramified primes p <= lim1)
    bad_prime_root bad_roots[kMaxBadPrimes]{};
    uint32_t bad_root_count = 0;
    bad_hensel_node *bad_nodes = nullptr;
    uint32_t bad_node_count = 0;
    uint32_t bad_col_count = 0;
};

// Conservative persistent & temporary byte quotes for building `gnfs_fb`.
void gnfs_fb_bytes(uint32_t lim0, uint32_t lim1, uint32_t deg, size_t &persist_bytes, size_t &scratch_bytes) noexcept;

// Build rational FB (<= lim0), algebraic FB (<= lim1), free relations, quadratic characters, and bad-ideal trees.
status gnfs_fb_build(const exec &e, const gnfs_poly &P, uint32_t lim0, uint32_t lim1, uint32_t small_bound,
                     float log_scale0, float log_scale1, frame &persist, frame &scratch, gnfs_fb &out) noexcept;

// Classify an algebraic prime factor `p^exp` dividing F(a, b) (with gcd(a, b) == 1, b > 0) into 0..2 exact
// canonical 64-bit GF(2) columns (emitting ONLY odd-parity columns into `cols_out[0..2)`).
// Returns number of columns written, or -1 if `p` is an unrecoverable ramified large prime (reject relation).
int gnfs_classify_alg_prime(const gnfs_fb &fb, const gnfs_poly &P, uint64_t p, uint32_t exp, int64_t a, uint64_t b,
                            uint64_t cols_out[2]) noexcept;

// Compute the 40-bit quadratic character mask for normal relation (a, b).
// Returns false iff some qc prime q_i divides (c_d * a - b * s_hat_i) (1-in-10^8 event; reject relation).
bool gnfs_compute_qc_normal(const gnfs_fb &fb, int64_t a, uint64_t b, uint64_t &qc_mask) noexcept;

// Compute the 40-bit quadratic character mask for free relation p.
uint64_t gnfs_compute_qc_free(const gnfs_fb &fb, uint64_t p) noexcept;

}  // namespace sbn4::factor::gnfs
