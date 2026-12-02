// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS polynomial representation, exact fixed-capacity signed big-int helpers,
// Murphy's alpha / E scoring, Base-m + Kleinjung (2008) Stage 1 + Bai-Bouvier-Kruppa-Zimmermann
// size/root optimization (`ropt`). Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sbn4::factor::gnfs {

inline constexpr uint32_t kMaxDegree = 6u;
inline constexpr uint32_t kMaxCoeffLimbs = 24u;  // up to 1536 bits (covers monic fhat for up to RSA-250!)

// Fixed-capacity signed integer for GNFS polynomial coefficients and small algebraic values.
struct sbig {
    core::limb w[kMaxCoeffLimbs]{};
    uint8_t n = 0;
    bool neg = false;

    void set_zero() noexcept {
        n = 0;
        neg = false;
    }
    bool is_zero() const noexcept { return n == 0; }
    void normalize() noexcept {
        while (n > 0 && w[n - 1] == 0) --n;
        if (n == 0) neg = false;
    }
    void set_u64(uint64_t v) noexcept {
        neg = false;
        if (v == 0) {
            n = 0;
        } else {
            w[0] = v;
            n = 1;
        }
    }
    void set_i64(int64_t v) noexcept {
        if (v == 0) {
            set_zero();
        } else if (v > 0) {
            neg = false;
            w[0] = uint64_t(v);
            n = 1;
        } else {
            neg = true;
            w[0] = uint64_t(-(v + 1)) + 1ull;
            n = 1;
        }
    }
    void set_limbs(const core::limb *src, size_t cnt, bool is_neg = false) noexcept {
        while (cnt > 0 && src[cnt - 1] == 0) --cnt;
        if (cnt == 0) {
            set_zero();
            return;
        }
        if (cnt > kMaxCoeffLimbs) cnt = kMaxCoeffLimbs;
        std::memcpy(w, src, cnt * sizeof(core::limb));
        n = uint8_t(cnt);
        neg = is_neg;
    }
    double to_double() const noexcept {
        if (n == 0) return 0.0;
        double acc = 0.0;
        const size_t lo = n > 3 ? size_t(n - 3) : 0u;
        for (size_t i = n; i-- > lo;) acc = acc * 18446744073709551616.0 + double(w[i]);
        if (lo > 0) {
            double scale = 1.0;
            for (size_t i = 0; i < lo; ++i) scale *= 18446744073709551616.0;
            acc *= scale;
        }
        return neg ? -acc : acc;
    }
};

// Exact sbig arithmetic helpers (all zero-heap, overflow-safe within kMaxCoeffLimbs).
int sbig_cmp_abs(const sbig &a, const sbig &b) noexcept;
int sbig_cmp(const sbig &a, const sbig &b) noexcept;
void sbig_add(sbig &out, const sbig &a, const sbig &b) noexcept;
void sbig_sub(sbig &out, const sbig &a, const sbig &b) noexcept;
void sbig_mul(sbig &out, const sbig &a, const sbig &b) noexcept;
void sbig_mul_i64(sbig &out, const sbig &a, int64_t b) noexcept;
void sbig_mul_u64(sbig &out, const sbig &a, uint64_t b) noexcept;
// Unsigned floor division & remainder of |a| / |b| (b > 0).
void sbig_divmod_abs(sbig &q, sbig &r, const sbig &a, const sbig &b) noexcept;
// Euclidean remainder a mod m in [0, m) for m > 0.
uint64_t sbig_mod_u64(const sbig &a, uint64_t m) noexcept;
// Signed a mod N (into out[0..nm) in [0, N)).
void sbig_mod_n(core::limb *out, const sbig &a, const core::limb *N, size_t nm) noexcept;
// Bit-length of |a|.
uint32_t sbig_bitlen(const sbig &a) noexcept;
// Evaluate homogeneous F(a, b) = sum_{i=0}^deg c[i] * a^i * b^(deg - i) exactly.
void poly_eval_homog_exact(sbig &out, const sbig *c, uint32_t deg, int64_t a, uint64_t b) noexcept;
// Evaluate G(a, b) = g1 * a - g0 * b exactly.
void poly_eval_rat_exact(sbig &out, const sbig &g1, const sbig &g0, int64_t a, uint64_t b) noexcept;

// Complete GNFS polynomial pair (f(x), g(x)) sharing common root m = g0 / g1 mod N:
//   f(x) = sum_{i=0}^deg c[i] * x^i,   c[deg] > 0,  gcd(c[0..deg]) == 1
//   g(x) = g1 * x - g0,                g1 > 0,      gcd(g0, g1) == 1
//   F(g0, g1) == 0 (mod N)
// Monic lift:
//   fhat(x) = c_d^(d-1) * f(x / c_d) = x^d + c_{d-1} x^{d-1} + c_d c_{d-2} x^{d-2} + ...
//   mhat    = c_d * m mod N
struct gnfs_poly {
    uint32_t deg = 0;
    sbig c[kMaxDegree + 1];
    sbig g1;
    sbig g0;
    sbig fhat[kMaxDegree + 1];
    core::limb m[16]{};
    core::limb mhat[16]{};
    uint8_t nm = 0;

    // Double-precision coefficients for fast norm estimation & skewness optimization
    double cd[kMaxDegree + 1]{};
    double g1_d = 0.0;
    double g0_d = 0.0;

    // Quality metrics
    double skew = 1.0;
    double lognorm = 0.0;
    double alpha = 0.0;
    double murphy_e = 0.0;
};

// Recompute cached double coefficients, monic fhat, m, mhat, skewness, and lognorm for `P`.
// Returns false if gcd(g1, N) > 1 or gcd(c_d, N) > 1 (in which case a factor of N is immediately available!).
bool gnfs_poly_finalize(gnfs_poly &P, const core::limb *N, size_t nm, const exec &e,
                        core::limb *lucky_factor = nullptr, size_t *lucky_limbs = nullptr) noexcept;

// Verify exact algebraic relation F(g0, g1) == 0 (mod N) and f(m) == 0 (mod N).
bool gnfs_poly_verify(const gnfs_poly &P, const core::limb *N, size_t nm, const exec &e) noexcept;

// Degree-general distinct roots of f(x) = sum_{i=0}^deg c[i] * x^i mod prime p < 2^63 (Cantor-Zassenhaus).
// Requires deg <= kMaxDegree and p prime (handles p == 2 cleanly). Returns count in [0, deg], sorted ascending.
// Note: if p | c[deg], finds affine roots of the reduced degree polynomial (caller checks projective root separately).
uint32_t poly_roots_mod_u64(const uint64_t *c_mod_p, uint32_t deg, uint64_t p, uint64_t *roots_out) noexcept;

// Test whether monic polynomial f(x) of degree `deg` (<= kMaxDegree) is irreducible over F_p (odd prime p < 2^63).
bool poly_is_irreducible_mod_u64(const uint64_t *c_mod_p, uint32_t deg, uint64_t p) noexcept;

// Compute optimal skewness `s > 0` and log-L2-norm of homogeneous F(x*sqrt(s), y/sqrt(s)) on [-1,1]^2.
void poly_optimize_skew(const double *cd, uint32_t deg, double &out_skew, double &out_lognorm) noexcept;

// Compute Murphy's alpha(f) over primes p <= bound (default 2000; more negative = better root properties).
double poly_murphy_alpha(const gnfs_poly &P, uint32_t bound = 2000u) noexcept;

// Compute Murphy's E(f, g, B0, B1, skew) (higher = higher expected smooth relation yield; area <= 0 => auto).
double poly_murphy_e(const gnfs_poly &P, double B0, double B1, double area = 0.0) noexcept;

struct poly_select_params {
    uint32_t degree = 0;         // 0 = auto from digit count (3 for <65d, 4 for 65..105d, 5 for >=105d)
    uint32_t ad_min = 0;         // 0 = auto
    uint32_t ad_max = 0;         // 0 = auto
    uint32_t ad_step = 0;        // 0 = auto (e.g. 60 or 210 for Kleinjung)
    uint32_t kleinjung_p_max = 0; // 0 = auto; >0 enables Kleinjung Stage 1 collision search up to p_max
    uint32_t ropt_effort = 1;    // 0 = skip ropt, 1 = fast, 2 = medium, 3 = deep
    double B0 = 1.0e6;           // rational smoothness bound for Murphy E ranking
    double B1 = 2.0e6;           // algebraic smoothness bound for Murphy E ranking
    bool enable_kleinjung = true;
};

struct poly_select_stats {
    uint32_t candidates_tested = 0;
    uint32_t ropt_tested = 0;
    double best_lognorm = 0.0;
    double best_alpha = 0.0;
    double best_murphy_e = 0.0;
};

// Select high-quality GNFS polynomial pair (f, g) for N[0..nm) using Base-m + Kleinjung 2008 + size/root opt.
// If a lucky factor of N is stumbled upon during selection (e.g. gcd(g1, N) > 1), sets `found_factor = true`.
status gnfs_poly_select(const exec &e, const core::limb *N, size_t nm, const poly_select_params &params,
                        gnfs_poly &best_out, poly_select_stats *stats = nullptr, bool *found_factor = nullptr,
                        core::limb *factor_out = nullptr, size_t *factor_limbs = nullptr) noexcept;

// Internal pure-CPU Stage-1/Stage-2 building blocks shared with the GPU Stage-1 Kleinjung driver.
void gnfs_poly_compute_m0(const sbig &sb_N, uint32_t deg, uint32_t ad, sbig &Ntilde_out, sbig &m0_out) noexcept;
bool gnfs_poly_eval_stage1_match(const sbig &sb_N, uint32_t deg, uint32_t ad, const sbig &Ntilde, const sbig &m0,
                                 uint32_t p1, uint32_t p2, int64_t i_val, uint64_t q, uint64_t rq, double l_max_d,
                                 uint32_t ropt_effort, double B0, double B1, bool skip_large_c2, gnfs_poly &cand_out,
                                 double &score_out, bool *bad_div_out = nullptr) noexcept;
void gnfs_poly_add_base_m_seeds(const sbig &sb_N, uint32_t deg, const poly_select_params &params, gnfs_poly *top,
                                double *top_score, uint32_t max_keep, uint32_t &n_top,
                                uint32_t &candidates_tested) noexcept;
status gnfs_poly_stage2_finalize(const exec &e, const core::limb *N, size_t nm, const poly_select_params &params,
                                 gnfs_poly *top, uint32_t n_top, uint32_t candidates_tested, gnfs_poly &best_out,
                                 poly_select_stats *stats = nullptr, bool *found_factor = nullptr,
                                 core::limb *factor_out = nullptr, size_t *factor_limbs = nullptr) noexcept;

}  // namespace sbn4::factor::gnfs
