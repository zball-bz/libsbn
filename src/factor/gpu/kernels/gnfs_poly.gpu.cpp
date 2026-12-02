// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source HIP + CUDA GPU Stage-1 Kleinjung (2008) polynomial selection kernels.
//   P0: Per-ad special-q k-tuple selection & exact CRT summands (pure 32-bit Mont, zero Euclid/div)
//   P1: Parallel d-th root mod p (AMM / Tonelli-Shanks) + division-free Hensel lift mod p^2 + coalesced crt32
//   P2: Shared-memory lock-free 32-bit atomicCAS hash-table collision engine (16KB/32KB LDS/SMEM, 0 spills)
#include "factor/gpu/gnfs_poly_gpu_ops.hpp"
#include "gpu/compat.hpp"
#include "gpu/prim/prim.hpp"
#include <cstdint>

#if SBN4_GPU_HIP
using native_stream_t = hipStream_t;
#elif SBN4_GPU_CUDA
using native_stream_t = cudaStream_t;
#else
#error "gnfs_poly.gpu.cpp must be compiled with hipcc (HIP) or nvcc (CUDA)"
#endif

namespace sbn4::factor::gnfs {
namespace {

// ============================================================================
// Pure 32-bit Montgomery Arithmetic (valid for all odd m < 2^31, zero division!)
// ============================================================================
SBN4_GPU_DEV uint32_t add_mod32_dev(uint32_t a, uint32_t b, uint32_t m) noexcept {
    const uint32_t s = a + b;
    return (s >= m) ? (s - m) : s;
}

SBN4_GPU_DEV uint32_t sub_mod32_dev(uint32_t a, uint32_t b, uint32_t m) noexcept {
    return (a >= b) ? (a - b) : (a + m - b);
}

SBN4_GPU_DEV uint32_t mont_mul32_dev(uint32_t a, uint32_t b, uint32_t m, uint32_t pinv) noexcept {
    const uint64_t ab = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    const uint32_t k = static_cast<uint32_t>(ab) * pinv;
    const uint32_t t = static_cast<uint32_t>((ab + static_cast<uint64_t>(k) * static_cast<uint64_t>(m)) >> 32u);
    return (t >= m) ? (t - m) : t;
}

SBN4_GPU_DEV uint32_t mont_pow32_dev(uint32_t base_m, uint32_t exp, uint32_t m, uint32_t pinv,
                                     uint32_t one_m) noexcept {
    uint32_t acc = one_m;
    uint32_t b = base_m;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) acc = mont_mul32_dev(acc, b, m, pinv);
        b = mont_mul32_dev(b, b, m, pinv);
        exp >>= 1u;
    }
    return acc;
}

// Exact 64-bit v mod odd m < 2^31 using 2 Montgomery products (zero 64-bit division!).
SBN4_GPU_DEV uint32_t u64_mod_odd32_dev(uint64_t v, uint32_t m, uint32_t pinv, uint32_t r1,
                                        uint32_t r2) noexcept {
    const uint32_t hi = static_cast<uint32_t>(v >> 32u);
    const uint32_t lo = static_cast<uint32_t>(v);
    const uint32_t hi_red = (hi != 0u) ? mont_mul32_dev(hi, r2, m, pinv) : 0u;
    const uint32_t lo_red = mont_mul32_dev(lo, r1, m, pinv);
    return add_mod32_dev(hi_red, lo_red, m);
}

// Exact 256-bit m0 mod odd m < 2^31 via 32-bit Montgomery Horner (zero division!).
SBN4_GPU_DEV uint32_t m0_mod_odd32_dev(const uint64_t m0_w[4], uint32_t m, uint32_t pinv,
                                       uint32_t r2) noexcept {
    uint32_t acc = 0u;
    auto feed_u64 = [&](uint64_t w) noexcept {
        const uint32_t hi = static_cast<uint32_t>(w >> 32u);
        const uint32_t lo = static_cast<uint32_t>(w);
        acc = add_mod32_dev(mont_mul32_dev(acc, r2, m, pinv), mont_mul32_dev(hi, r2, m, pinv), m);
        acc = add_mod32_dev(mont_mul32_dev(acc, r2, m, pinv), mont_mul32_dev(lo, r2, m, pinv), m);
    };
    if (m0_w[3] != 0ull) feed_u64(m0_w[3]);
    if (m0_w[2] != 0ull || acc != 0u) feed_u64(m0_w[2]);
    if (m0_w[1] != 0ull || acc != 0u) feed_u64(m0_w[1]);
    feed_u64(m0_w[0]);
    return mont_mul32_dev(acc, 1u, m, pinv);
}

// Exact Adleman-Manders-Miller / Tonelli-Shanks prime-power d-th root in Montgomery form mod p.
// Solves x^d == a_m (mod p) when p - 1 = d^s * t, gcd(d, t) = 1, a_m^((p-1)/d) == 1 (already checked).
SBN4_GPU_DEV uint32_t amm_prime_root_m_dev(uint32_t a_m, uint32_t d, uint32_t s_exp, uint32_t e_amm, uint32_t kt_exp,
                                           uint32_t c_m, uint32_t zeta_m, uint32_t p, uint32_t pinv,
                                           uint32_t one_m) noexcept {
    uint32_t r_m = mont_pow32_dev(a_m, e_amm, p, pinv, one_m);
    if (s_exp <= 1u) return r_m;
    uint32_t h_m = mont_pow32_dev(a_m, kt_exp, p, pinv, one_m);
    for (uint32_t iter = 0u; iter < 32u && h_m != one_m; ++iter) {
        uint32_t hm = h_m;
        uint32_t h_prev = h_m;
        uint32_t m = 0u;
        while (hm != one_m && m < s_exp) {
            h_prev = hm;
            hm = mont_pow32_dev(hm, d, p, pinv, one_m);
            ++m;
        }
        if (m == 0u || m >= s_exp) break;
        // b = c^(d^(s - m - 1))
        uint32_t b_m = c_m;
        const uint32_t steps = s_exp - m - 1u;
        for (uint32_t k = 0u; k < steps; ++k) b_m = mont_pow32_dev(b_m, d, p, pinv, one_m);
        const uint32_t bd_m = mont_pow32_dev(b_m, d, p, pinv, one_m);
        uint32_t z_m = zeta_m;
        uint32_t bj_m = b_m;
        uint32_t bdj_m = bd_m;
        for (uint32_t j = 1u; j < d; ++j) {
            if (mont_mul32_dev(h_prev, z_m, p, pinv) == one_m) {
                r_m = mont_mul32_dev(r_m, bj_m, p, pinv);
                h_m = mont_mul32_dev(h_m, bdj_m, p, pinv);
                break;
            }
            z_m = mont_mul32_dev(z_m, zeta_m, p, pinv);
            bj_m = mont_mul32_dev(bj_m, b_m, p, pinv);
            bdj_m = mont_mul32_dev(bdj_m, bd_m, p, pinv);
        }
    }
    return r_m;
}

// Find root count nr in [0, deg] and first root r0_out of x^deg == a (mod p) for odd prime p <= 46340.
// Remaining roots are generated on the fly with ZERO local arrays:
//   nr == 1: {r0}
//   nr == 2: {r0, p - r0}
//   nr == deg (deg in {3, 4, 5}): {r0 * zeta^j mod p, j = 0..deg-1}
SBN4_GPU_DEV uint32_t dth_first_root_mod_p_dev(uint32_t a, uint32_t deg, const gnfs_poly_prime_meta &pm,
                                               uint32_t &r0_out) noexcept {
    if (a == 0u) return 0u;
    const uint32_t p = pm.p;
    const uint32_t pinv = pm.p_pinv;
    const uint32_t one_m = pm.p_r1;
    const uint32_t a_m = mont_mul32_dev(a, pm.p_r2, p, pinv);
    const uint32_t mode = pm.mode;

    if (mode == 0u) {
        const uint32_t r0_m = mont_pow32_dev(a_m, pm.e_root, p, pinv, one_m);
        r0_out = mont_mul32_dev(r0_m, 1u, p, pinv);
        return 1u;
    }

    if (mode == 1u || mode == 2u) {
        const uint32_t euler_e = (p - 1u) / deg;
        if (mont_pow32_dev(a_m, euler_e, p, pinv, one_m) != one_m) return 0u;
        const uint32_t zeta_m = mont_mul32_dev(pm.zeta, pm.p_r2, p, pinv);
        const uint32_t r_m =
            (mode == 1u)
                ? mont_pow32_dev(a_m, pm.e_root, p, pinv, one_m)
                : amm_prime_root_m_dev(a_m, deg, pm.s_exp, pm.e_root, pm.kt_exp, pm.nrr_t_m, zeta_m, p, pinv, one_m);
        r0_out = mont_mul32_dev(r_m, 1u, p, pinv);
        return deg;
    }

    if (mode == 3u) {
        const uint32_t s_m = mont_pow32_dev(a_m, pm.e_root, p, pinv, one_m);
        if (mont_mul32_dev(s_m, s_m, p, pinv) != a_m) return 0u;
        uint32_t r_m = mont_pow32_dev(s_m, pm.e_root, p, pinv, one_m);
        if (mont_mul32_dev(r_m, r_m, p, pinv) != s_m) {
            const uint32_t ns_m = (s_m == 0u) ? 0u : (p - s_m);
            r_m = mont_pow32_dev(ns_m, pm.e_root, p, pinv, one_m);
            if (mont_mul32_dev(r_m, r_m, p, pinv) != ns_m) return 0u;
        }
        r0_out = mont_mul32_dev(r_m, 1u, p, pinv);
        return 2u;
    }

    const uint32_t euler_e = (p - 1u) >> 2u;
    if (mont_pow32_dev(a_m, euler_e, p, pinv, one_m) != one_m) return 0u;
    const uint32_t neg_one_m = p - one_m;
    const uint32_t y_m =
        amm_prime_root_m_dev(a_m, 2u, pm.s_exp, pm.e_root, pm.kt_exp, pm.nrr_t_m, neg_one_m, p, pinv, one_m);
    const uint32_t r_m =
        amm_prime_root_m_dev(y_m, 2u, pm.s_exp, pm.e_root, pm.kt_exp, pm.nrr_t_m, neg_one_m, p, pinv, one_m);
    r0_out = mont_mul32_dev(r_m, 1u, p, pinv);
    return 4u;
}

// Division-free Hensel lift of root x1 of x^deg == nt_p2 (mod p) to r = (x2 - m0_p2) mod p^2.
// Uses exact odd-inverse multiplication val * (-p_pinv) = val / p (1 IMUL, zero division!).
SBN4_GPU_DEV uint32_t hensel_lift_shift_p2_dev(uint32_t x1, uint32_t deg, const gnfs_poly_prime_meta &pm,
                                               uint32_t nt_p2, uint32_t m0_p2, uint32_t d_nt_inv_m) noexcept {
    const uint32_t p = pm.p;
    const uint32_t p2 = pm.p2;
    const uint32_t p2_pinv = pm.p2_pinv;
    const uint32_t xm = mont_mul32_dev(x1, pm.p2_r2, p2, p2_pinv);
    const uint32_t x2m = mont_mul32_dev(xm, xm, p2, p2_pinv);
    uint32_t xpm = x2m;
    if (deg == 3u) {
        xpm = mont_mul32_dev(x2m, xm, p2, p2_pinv);
    } else if (deg == 4u) {
        xpm = mont_mul32_dev(x2m, x2m, p2, p2_pinv);
    } else {
        const uint32_t x4m = mont_mul32_dev(x2m, x2m, p2, p2_pinv);
        xpm = mont_mul32_dev(x4m, xm, p2, p2_pinv);
    }
    const uint32_t xp_d = mont_mul32_dev(xpm, 1u, p2, p2_pinv);
    const uint32_t val = sub_mod32_dev(xp_d, nt_p2, p2);
    // Exact division qv = val / p (since p | val and val < p^2 < 2^31!)
    const uint32_t qv = val * (0u - pm.p_pinv);
    // dinv = (x1 * d_nt_inv) mod p; qd = (qv * dinv) mod p (all in Mont32 mod p!)
    const uint32_t dinv_std = mont_mul32_dev(x1, d_nt_inv_m, p, pm.p_pinv);
    const uint32_t dinv_m = mont_mul32_dev(dinv_std, pm.p_r2, p, pm.p_pinv);
    const uint32_t qd = mont_mul32_dev(qv, dinv_m, p, pm.p_pinv);
    const uint32_t delta = (qd != 0u) ? (p - qd) : 0u;
    const uint32_t x2 = x1 + delta * p;
    return sub_mod32_dev(x2, m0_p2, p2);
}

// Compute nt_p = (d^d * ad^(d-1) * N) mod p and nt_p2 = (d^d * ad^(d-1) * N) mod p^2 cleanly in Mont32.
SBN4_GPU_DEV bool eval_ntilde_mod_p_p2_dev(uint32_t ad, uint32_t deg, uint32_t d_pow_d,
                                           const gnfs_poly_prime_meta &pm, uint32_t &nt_p_out,
                                           uint32_t &nt_p2_out) noexcept {
    const uint32_t p = pm.p;
    if (pm.n_mod_p == 0u) return false;
    const uint32_t ad_m_p = mont_mul32_dev(ad, pm.p_r2, p, pm.p_pinv);
    if (ad_m_p == 0u) return false;
    uint32_t ad_dm1_m = ad_m_p;
    for (uint32_t j = 1u; j + 1u < deg; ++j) ad_dm1_m = mont_mul32_dev(ad_dm1_m, ad_m_p, p, pm.p_pinv);
    const uint32_t dp_m_p = mont_mul32_dev(d_pow_d, pm.p_r2, p, pm.p_pinv);
    if (dp_m_p == 0u) return false;
    const uint32_t tmp_p = mont_mul32_dev(dp_m_p, ad_dm1_m, p, pm.p_pinv);
    nt_p_out = mont_mul32_dev(tmp_p, pm.n_mod_p, p, pm.p_pinv);
    if (nt_p_out == 0u) return false;

    const uint32_t p2 = pm.p2;
    const uint32_t ad_m_p2 = mont_mul32_dev(ad, pm.p2_r2, p2, pm.p2_pinv);
    uint32_t ad_dm1_p2 = ad_m_p2;
    for (uint32_t j = 1u; j + 1u < deg; ++j) ad_dm1_p2 = mont_mul32_dev(ad_dm1_p2, ad_m_p2, p2, pm.p2_pinv);
    const uint32_t dp_m_p2 = mont_mul32_dev(d_pow_d, pm.p2_r2, p2, pm.p2_pinv);
    const uint32_t tmp_p2 = mont_mul32_dev(dp_m_p2, ad_dm1_p2, p2, pm.p2_pinv);
    nt_p2_out = mont_mul32_dev(tmp_p2, pm.n_mod_p2, p2, pm.p2_pinv);
    return true;
}

SBN4_GPU_DEV uint32_t mix32_dev(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x85ebca6bu;
    x ^= x >> 13u;
    x *= 0xc2b2ae35u;
    x ^= x >> 16u;
    return x;
}

// ============================================================================
// Helper: Zero batch headers & job root counters on stream (zero host sync!)
// ============================================================================
SBN4_GPU_GLOBAL void p_zero_batch_kernel(uint32_t *__restrict__ d_n_jobs, uint32_t *__restrict__ d_match_hdr,
                                         uint32_t *__restrict__ d_job_nroots, uint32_t max_jobs) {
    const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gtid == 0u) d_n_jobs[0] = 0u;
    if (gtid < 4u) d_match_hdr[gtid] = 0u;
    for (uint32_t i = gtid; i < max_jobs; i += gridDim.x * blockDim.x) d_job_nroots[i] = 0u;
}

// ============================================================================
// P0: Per-ad Special-q k-tuple selection & exact CRT summands (64 threads/ad)
// ============================================================================
SBN4_GPU_GLOBAL __launch_bounds__(64) void p0_select_sq_jobs_kernel(
    const gnfs_poly_ad_desc *__restrict__ d_ads, uint32_t n_ad, uint32_t deg, uint32_t d_pow_d,
    const gnfs_poly_prime_meta *__restrict__ d_sq_pool, uint32_t n_sq_pool, uint32_t umax, uint32_t k_cap,
    uint32_t k_prod_lim, double p12_est, double l_max_d, uint32_t q_per_ad, uint32_t enable_q1, uint32_t max_jobs,
    gnfs_poly_job *__restrict__ d_jobs, uint32_t *__restrict__ d_n_jobs, uint32_t *__restrict__ d_match_hdr) {
    SBN4_GPU_SHARED uint32_t s_valid[kPolyGpuMaxSqPool];
    SBN4_GPU_SHARED uint32_t s_sq_r[kPolyGpuMaxSqPool][kPolyGpuMaxDeg];
    SBN4_GPU_SHARED uint32_t s_sq_p[kPolyGpuMaxSqPool];
    SBN4_GPU_SHARED uint32_t s_sq_si[kPolyGpuMaxSqPool];
    SBN4_GPU_SHARED uint32_t s_idx_q[kPolyGpuMaxK];
    SBN4_GPU_SHARED gnfs_poly_job s_jb;

    const uint32_t ad_idx = blockIdx.x;
    if (ad_idx >= n_ad) return;
    const uint32_t tid = threadIdx.x;
    const gnfs_poly_ad_desc *__restrict__ ad_d = &d_ads[ad_idx];
    if (ad_d->m0_d < 1000.0) return;

    if (tid < kPolyGpuMaxSqPool) s_valid[tid] = 0u;
    if (tid < n_sq_pool) {
        const gnfs_poly_prime_meta pm = d_sq_pool[tid];
        uint32_t nt_q = 0u, nt_q2 = 0u;
        if (eval_ntilde_mod_p_p2_dev(ad_d->ad, deg, d_pow_d, pm, nt_q, nt_q2)) {
            uint32_t r0 = 0u;
            const uint32_t nr = dth_first_root_mod_p_dev(nt_q, deg, pm, r0);
            if (nr == deg) {
                const uint32_t m0_q2 = m0_mod_odd32_dev(ad_d->m0_w, pm.p2, pm.p2_pinv, pm.p2_r2);
                const uint32_t d_nt_m = mont_mul32_dev(deg * nt_q, pm.p_r2, pm.p, pm.p_pinv);
                const uint32_t d_nt_inv_m = mont_pow32_dev(d_nt_m, pm.p - 2u, pm.p, pm.p_pinv, pm.p_r1);
                const uint32_t zeta_m = mont_mul32_dev(pm.zeta, pm.p_r2, pm.p, pm.p_pinv);
                uint32_t r_cur = r0;
                for (uint32_t j = 0u; j < deg; ++j) {
                    s_sq_r[tid][j] = hensel_lift_shift_p2_dev(r_cur, deg, pm, nt_q2, m0_q2, d_nt_inv_m);
                    r_cur = mont_mul32_dev(r_cur, zeta_m, pm.p, pm.p_pinv);
                }
                s_valid[tid] = 1u;
            }
        }
    }
    SBN4_GPU_SYNC();

    if (tid != 0u) return;

    const double umax_d = static_cast<double>(umax);
    const double m0_d = ad_d->m0_d;

    if (enable_q1 != 0u && umax_d < 0.25 * m0_d) {
        const uint32_t slot = atomicAdd(d_n_jobs, 1u);
        if (slot < max_jobs) {
            gnfs_poly_job *__restrict__ dst = &d_jobs[slot];
            dst->q = 1ull;
            dst->Q2 = 1ull;
            dst->ad_idx = ad_idx;
            dst->k = 0u;
        } else {
            atomicAdd(&d_match_hdr[2], 1u);
        }
    }

    uint32_t n_sq = 0u;
    for (uint32_t si = 0u; si < n_sq_pool; ++si) {
        if (s_valid[si] != 0u) {
            s_sq_si[n_sq] = si;
            s_sq_p[n_sq] = d_sq_pool[si].p;
            ++n_sq;
        }
    }
    if (n_sq == 0u) return;

    uint32_t k = 0u;
    uint64_t prod_r = 1ull;
    double q_est = 1.0;
    while (k < n_sq && k < k_cap && prod_r < static_cast<uint64_t>(k_prod_lim)) {
        const double nq_val = q_est * static_cast<double>(s_sq_p[k]);
        if (nq_val > static_cast<double>(1ull << 30u)) break;
        if (p12_est * nq_val > l_max_d) break;
        if (umax_d * umax_d * nq_val >= m0_d) break;
        if (umax_d * nq_val * nq_val >= 0.25 * m0_d) break;
        q_est = nq_val;
        prod_r *= deg;
        ++k;
    }
    if (k == 0u) return;

    for (uint32_t t = 0u; t < k; ++t) s_idx_q[t] = t;
    uint32_t emitted = 0u;

    for (uint32_t step = 0u; step < 512u && emitted < q_per_ad; ++step) {
        uint64_t q = 1ull;
        bool q_ok = true;
        for (uint32_t t = 0u; t < k; ++t) {
            const uint32_t qp = s_sq_p[s_idx_q[t]];
            if (q > (1ull << 30u) / qp) {
                q_ok = false;
                break;
            }
            q *= qp;
        }
        const double qd = static_cast<double>(q);
        if (q_ok && p12_est * qd <= l_max_d && umax_d * umax_d * qd < m0_d && umax_d * qd * qd < 0.25 * m0_d) {
            const uint64_t Q2 = q * q;
            s_jb.q = q;
            s_jb.Q2 = Q2;
            s_jb.ad_idx = ad_idx;
            s_jb.k = k;
            bool crt_ok = true;
            for (uint32_t t = 0u; t < k; ++t) {
                const uint32_t si = s_sq_si[s_idx_q[t]];
                s_jb.si[t] = static_cast<uint16_t>(si);
                if (k == 1u) {
                    for (uint32_t j = 0u; j < deg; ++j) s_jb.crt_term[0][j] = s_sq_r[si][j];
                } else {
                    const gnfs_poly_prime_meta pm = d_sq_pool[si];
                    const uint32_t qi2 = pm.p2;
                    const uint64_t Mt = Q2 / static_cast<uint64_t>(qi2);
                    const uint32_t mt_mod = u64_mod_odd32_dev(Mt, qi2, pm.p2_pinv, pm.p2_r1, pm.p2_r2);
                    if (mt_mod == 0u) {
                        crt_ok = false;
                        break;
                    }
                    const uint32_t mt_m = mont_mul32_dev(mt_mod, pm.p2_r2, qi2, pm.p2_pinv);
                    const uint32_t phi_m1 = pm.p * (pm.p - 1u) - 1u;
                    const uint32_t inv_m = mont_pow32_dev(mt_m, phi_m1, qi2, pm.p2_pinv, pm.p2_r1);
                    for (uint32_t j = 0u; j < deg; ++j) {
                        const uint32_t coeff = mont_mul32_dev(s_sq_r[si][j], inv_m, qi2, pm.p2_pinv);
                        s_jb.crt_term[t][j] = static_cast<uint64_t>(coeff) * Mt;
                    }
                }
            }
            if (crt_ok) {
                const uint32_t slot = atomicAdd(d_n_jobs, 1u);
                if (slot < max_jobs) {
                    d_jobs[slot] = s_jb;
                    ++emitted;
                } else {
                    atomicAdd(&d_match_hdr[2], 1u);
                    break;
                }
            }
        }

        bool more_c = false;
        for (uint32_t pos = k; pos-- > 0u;) {
            if (s_idx_q[pos] + (k - pos) < n_sq) {
                ++s_idx_q[pos];
                for (uint32_t j = pos + 1u; j < k; ++j) s_idx_q[j] = s_idx_q[j - 1u] + 1u;
                more_c = true;
                break;
            }
        }
        if (!more_c) break;
    }
}

// ============================================================================
// P1: Parallel d-th root lifting mod p^2 + coalesced crt32 projection (256T)
// ============================================================================
SBN4_GPU_GLOBAL __launch_bounds__(256) void p1_lift_roots_crt_kernel(
    const gnfs_poly_ad_desc *__restrict__ d_ads, const gnfs_poly_job *__restrict__ d_jobs,
    const uint32_t *__restrict__ d_n_jobs, uint32_t deg, uint32_t d_pow_d,
    const gnfs_poly_prime_meta *__restrict__ d_primes, uint32_t n_P, const uint32_t *__restrict__ d_sq_inv_q2_m32,
    uint32_t k_cap, uint32_t root_stride, uint32_t *__restrict__ d_job_nroots,
    gnfs_poly_root_entry *__restrict__ d_roots, uint32_t *__restrict__ d_crt32, uint32_t *__restrict__ d_match_hdr) {
    const uint32_t job_idx = blockIdx.x;
    if (job_idx >= d_n_jobs[0]) return;
    const uint32_t pi = blockIdx.y * 256u + threadIdx.x;
    if (pi >= n_P) return;

    const gnfs_poly_job *__restrict__ jb = &d_jobs[job_idx];
    const gnfs_poly_ad_desc *__restrict__ ad_d = &d_ads[jb->ad_idx];
    const gnfs_poly_prime_meta pm = d_primes[pi];

    uint32_t nt_p = 0u, nt_p2 = 0u;
    if (!eval_ntilde_mod_p_p2_dev(ad_d->ad, deg, d_pow_d, pm, nt_p, nt_p2)) return;

    uint32_t r0 = 0u;
    const uint32_t nr = dth_first_root_mod_p_dev(nt_p, deg, pm, r0);
    if (nr == 0u) return;

    const uint32_t p2 = pm.p2;
    const uint32_t p2_pinv = pm.p2_pinv;
    const uint32_t m0_p2 = m0_mod_odd32_dev(ad_d->m0_w, p2, p2_pinv, pm.p2_r2);
    const uint32_t d_nt_m = mont_mul32_dev(deg * nt_p, pm.p_r2, pm.p, pm.p_pinv);
    const uint32_t d_nt_inv_m = mont_pow32_dev(d_nt_m, pm.p - 2u, pm.p, pm.p_pinv, pm.p_r1);

    const uint32_t jb_k = jb->k;
    uint32_t inv_qq_m = pm.p2_r1;
    if (jb_k > 0u) {
        inv_qq_m = d_sq_inv_q2_m32[static_cast<size_t>(jb->si[0]) * n_P + pi];
        for (uint32_t t = 1u; t < jb_k; ++t) {
            const uint32_t fac = d_sq_inv_q2_m32[static_cast<size_t>(jb->si[t]) * n_P + pi];
            inv_qq_m = mont_mul32_dev(inv_qq_m, fac, p2, p2_pinv);
        }
    }

    const uint32_t r_base = atomicAdd(&d_job_nroots[job_idx], nr);
    if (r_base + nr > root_stride) {
        atomicAdd(&d_match_hdr[3], 1u);
        return;
    }

    gnfs_poly_root_entry *dst_roots = d_roots + static_cast<size_t>(job_idx) * root_stride;
    const uint32_t zeta_m = (nr > 2u) ? mont_mul32_dev(pm.zeta, pm.p_r2, pm.p, pm.p_pinv) : 0u;
    uint32_t r_cur = r0;
    for (uint32_t j = 0u; j < nr; ++j) {
        const uint32_t r_lifted = hensel_lift_shift_p2_dev(r_cur, deg, pm, nt_p2, m0_p2, d_nt_inv_m);
        const uint32_t bu = (jb_k > 0u) ? mont_mul32_dev(r_lifted, inv_qq_m, p2, p2_pinv) : r_lifted;
        dst_roots[r_base + j] = gnfs_poly_root_entry{p2, bu, pm.p, pi};
        if (nr == 2u) {
            r_cur = pm.p - r_cur;
        } else if (nr > 2u) {
            r_cur = mont_mul32_dev(r_cur, zeta_m, pm.p, pm.p_pinv);
        }
    }

    if (jb_k > 0u) {
        const size_t job_crt_off = static_cast<size_t>(job_idx) * (k_cap * deg) * root_stride;
        for (uint32_t t = 0u; t < jb_k; ++t) {
            for (uint32_t j = 0u; j < deg; ++j) {
                const uint32_t tm = u64_mod_odd32_dev(jb->crt_term[t][j], p2, p2_pinv, pm.p2_r1, pm.p2_r2);
                const uint32_t val = mont_mul32_dev(tm, inv_qq_m, p2, p2_pinv);
                uint32_t *row_dst = d_crt32 + job_crt_off + static_cast<size_t>(t * deg + j) * root_stride;
                for (uint32_t rr = 0u; rr < nr; ++rr) row_dst[r_base + rr] = val;
            }
        }
    }
}

// ============================================================================
// P2: Shared-Memory Lock-Free 32-bit Hash-Table Collision Engine (0 spills!)
// Grid: (max_prefs, max_jobs) -> all CTAs of the same job share L2 d_crt32/d_roots!
// ============================================================================
template <uint32_t kHtBits, bool kPosIvOnly>
SBN4_GPU_GLOBAL
#if SBN4_GPU_CUDA
__launch_bounds__(256, 2)
#else
__launch_bounds__(256)
#endif
void p2_collide_ht_kernel(const gnfs_poly_job *__restrict__ d_jobs, const uint32_t *__restrict__ d_n_jobs,
                          const uint32_t *__restrict__ d_job_nroots, const gnfs_poly_root_entry *__restrict__ d_roots,
                          const uint32_t *__restrict__ d_crt32, uint32_t deg, uint32_t k_cap, uint32_t root_stride,
                          uint32_t umax, uint32_t *__restrict__ d_match_hdr,
                          gnfs_poly_match_rec *__restrict__ d_matches, uint32_t match_cap) {
    constexpr uint32_t kHtCap = 1u << kHtBits;
    constexpr uint32_t kHtMask = kHtCap - 1u;
    constexpr uint32_t kTagShift = 13u;
    constexpr uint32_t kRootMask = (1u << kTagShift) - 1u;

    SBN4_GPU_SHARED uint32_t s_ht[kHtCap];

    const uint32_t job_idx = blockIdx.y;
    if (job_idx >= d_n_jobs[0]) return;
    const uint32_t n_roots_raw = d_job_nroots[job_idx];
    const uint32_t n_roots = (n_roots_raw < root_stride) ? n_roots_raw : root_stride;
    if (n_roots < 2u) return;

    const gnfs_poly_job *__restrict__ jb = &d_jobs[job_idx];
    const uint32_t k = jb->k;
    const uint64_t jb_q = jb->q;
    const uint32_t jb_ad_idx = jb->ad_idx;
    uint32_t n_prefs = 1u;
    for (uint32_t t = 1u; t < k; ++t) n_prefs *= deg;
    const uint32_t pref = blockIdx.x;
    if (pref >= n_prefs) return;

    uint32_t ind0 = 0u, ind1 = 0u, ind2 = 0u;
    uint64_t rq_pref_val = 0ull;
    if (k == 2u) {
        ind0 = pref;
        rq_pref_val = jb->crt_term[0][ind0];
    } else if (k == 3u) {
        ind1 = pref % deg;
        ind0 = pref / deg;
        rq_pref_val = jb->crt_term[0][ind0] + jb->crt_term[1][ind1];
    } else if (k == 4u) {
        uint32_t tmp = pref;
        ind2 = tmp % deg;
        tmp /= deg;
        ind1 = tmp % deg;
        ind0 = tmp / deg;
        rq_pref_val = jb->crt_term[0][ind0] + jb->crt_term[1][ind1] + jb->crt_term[2][ind2];
    }

    const uint32_t tid = threadIdx.x;
    const gnfs_poly_root_entry *__restrict__ job_roots = d_roots + static_cast<size_t>(job_idx) * root_stride;
    const uint32_t *__restrict__ job_crt = d_crt32 + static_cast<size_t>(job_idx) * (k_cap * deg) * root_stride;
    const uint32_t *__restrict__ crt_r0 = (k > 1u) ? (job_crt + static_cast<size_t>(ind0) * root_stride) : nullptr;
    const uint32_t *__restrict__ crt_r1 =
        (k > 2u) ? (job_crt + static_cast<size_t>(deg + ind1) * root_stride) : nullptr;
    const uint32_t *__restrict__ crt_r2 =
        (k > 3u) ? (job_crt + static_cast<size_t>(2u * deg + ind2) * root_stride) : nullptr;

    const uint32_t r_last_end = (k == 0u) ? 1u : deg;
    uint4 *__restrict__ s_ht4 = reinterpret_cast<uint4 *>(s_ht);
    constexpr uint32_t kHtVec4 = kHtCap >> 2u;

    for (uint32_t r_last = 0u; r_last < r_last_end; ++r_last) {
        // Vectorized 128-bit SMEM clear (4-8 stores/thread)
        for (uint32_t w = tid; w < kHtVec4; w += 256u) s_ht4[w] = make_uint4(0u, 0u, 0u, 0u);
        SBN4_GPU_SYNC();

        const uint64_t rq_raw = (k == 0u) ? 0ull : (rq_pref_val + jb->crt_term[k - 1u][r_last]);
        const uint32_t *__restrict__ crt_last =
            (k == 0u) ? nullptr : (job_crt + static_cast<size_t>((k - 1u) * deg + r_last) * root_stride);

        auto eval_rq_s = [&](uint32_t idx, uint32_t p2) noexcept -> uint32_t {
            if (k == 0u) return 0u;
            uint32_t acc = crt_last[idx];
            if (k > 1u) acc = add_mod32_dev(acc, crt_r0[idx], p2);
            if (k > 2u) acc = add_mod32_dev(acc, crt_r1[idx], p2);
            if (k > 3u) acc = add_mod32_dev(acc, crt_r2[idx], p2);
            return acc;
        };

        auto insert_iv = [&](int32_t iv_s, uint32_t r_idx, uint32_t my_p) noexcept {
            const uint32_t h32 = mix32_dev(static_cast<uint32_t>(iv_s));
            uint32_t h = h32 & kHtMask;
            const uint32_t tag = h32 >> kTagShift;
            const uint32_t packed = (tag << kTagShift) | (r_idx + 1u);

            for (uint32_t probe = 0u; probe < 96u; ++probe) {
                const uint32_t old = atomicCAS(&s_ht[h], 0u, packed);
                if (old == 0u) return;
                if ((old >> kTagShift) == tag) {
                    const uint32_t r_o = (old & kRootMask) - 1u;
                    const gnfs_poly_root_entry ro = job_roots[r_o];
                    if (ro.p != my_p) {
                        const uint32_t rq_o = eval_rq_s(r_o, ro.p2);
                        const uint32_t u_o = sub_mod32_dev(ro.bu, rq_o, ro.p2);
                        bool exact = false;
                        if constexpr (kPosIvOnly) {
                            uint32_t rem = static_cast<uint32_t>(iv_s);
                            while (rem >= ro.p2) rem -= ro.p2;
                            exact = (rem == u_o);
                        } else {
                            int64_t rem = static_cast<int64_t>(iv_s) % static_cast<int64_t>(ro.p2);
                            if (rem < 0ll) rem += static_cast<int64_t>(ro.p2);
                            exact = (static_cast<uint32_t>(rem) == u_o);
                        }
                        if (exact) {
                            const uint32_t slot = atomicAdd(&d_match_hdr[0], 1u);
                            if (slot < match_cap) {
                                d_matches[slot] = gnfs_poly_match_rec{
                                    jb_q, rq_raw, jb_ad_idx, iv_s, static_cast<uint16_t>(ro.p),
                                    static_cast<uint16_t>(my_p), 0u};
                            } else {
                                atomicAdd(&d_match_hdr[1], 1u);
                            }
                        }
                    }
                }
                h = (h + 1u) & kHtMask;
            }
        };

        for (uint32_t r = tid; r < n_roots; r += 256u) {
            const uint4 raw = reinterpret_cast<const uint4 *>(job_roots)[r];
            const uint32_t p2 = raw.x;
            const uint32_t bu = raw.y;
            const uint32_t my_p = raw.z;
            const uint32_t rq_s = eval_rq_s(r, p2);
            const uint32_t u = sub_mod32_dev(bu, rq_s, p2);

            if constexpr (kPosIvOnly) {
                for (uint32_t iv = u; iv <= umax; iv += p2) {
                    insert_iv(static_cast<int32_t>(iv), r, my_p);
                }
            } else {
                const int64_t umax64 = static_cast<int64_t>(umax);
                const int64_t p2s = static_cast<int64_t>(p2);
                for (int64_t iv = static_cast<int64_t>(u); iv <= umax64; iv += p2s) {
                    insert_iv(static_cast<int32_t>(iv), r, my_p);
                }
                for (int64_t iv = static_cast<int64_t>(u) - p2s; iv >= -umax64; iv -= p2s) {
                    insert_iv(static_cast<int32_t>(iv), r, my_p);
                }
            }
        }
        SBN4_GPU_SYNC();
    }
}

// ============================================================================
// Host Launch Wrappers
// ============================================================================
status check_launch() noexcept {
#if SBN4_GPU_HIP
    const hipError_t e = hipGetLastError();
    return (e == hipSuccess) ? ok_status() : status{code::integrity, subject::none, uint32_t(e), 0, 0};
#else
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? ok_status() : status{code::integrity, subject::none, uint32_t(e), 0, 0};
#endif
}

#if SBN4_GPU_CUDA
template <uint32_t kHtBits, bool kPosIvOnly>
inline void cuda_prefer_max_shared_poly() noexcept {
    static bool done = false;
    if (!done) {
        (void)cudaFuncSetAttribute(p2_collide_ht_kernel<kHtBits, kPosIvOnly>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
}
#endif

status op_select_sq_jobs(const gnfs_poly_gpu_ctx_dev &ctx, const gnfs_poly_gpu_batch_dev &bt,
                         gpu::stream_t st) noexcept {
    if (bt.n_ad == 0u) return ok_status();
    const auto nst = static_cast<native_stream_t>(st);
    {
        const uint32_t zb = (bt.max_jobs + 255u) >> 8u;
        const dim3 grid(zb > 0u ? zb : 1u, 1u, 1u);
        const dim3 block(256u, 1u, 1u);
        SBN4_GPU_LAUNCH(p_zero_batch_kernel, grid, block, 0u, nst, bt.d_n_jobs, bt.d_match_hdr, bt.d_job_nroots,
                        bt.max_jobs);
        status zs = check_launch();
        if (!zs.ok()) return zs;
    }
    const dim3 grid(bt.n_ad, 1u, 1u);
    const dim3 block(64u, 1u, 1u);
    SBN4_GPU_LAUNCH(p0_select_sq_jobs_kernel, grid, block, 0u, nst, bt.d_ads, bt.n_ad, ctx.deg, ctx.d_pow_d,
                    ctx.d_sq_pool, ctx.n_sq_pool, ctx.umax, ctx.k_cap, ctx.k_prod_lim, ctx.p12_est, ctx.l_max_d,
                    bt.q_per_ad, ctx.enable_q1 ? 1u : 0u, bt.max_jobs, bt.d_jobs, bt.d_n_jobs, bt.d_match_hdr);
    return check_launch();
}

status op_lift_roots_crt(const gnfs_poly_gpu_ctx_dev &ctx, const gnfs_poly_gpu_batch_dev &bt,
                         gpu::stream_t st) noexcept {
    if (bt.max_jobs == 0u || ctx.n_P == 0u) return ok_status();
    const auto nst = static_cast<native_stream_t>(st);
    const uint32_t gy = (ctx.n_P + 255u) >> 8u;
    const dim3 grid(bt.max_jobs, gy, 1u);
    const dim3 block(256u, 1u, 1u);
    SBN4_GPU_LAUNCH(p1_lift_roots_crt_kernel, grid, block, 0u, nst, bt.d_ads, bt.d_jobs, bt.d_n_jobs, ctx.deg,
                    ctx.d_pow_d, ctx.d_primes, ctx.n_P, ctx.d_sq_inv_q2_m32, ctx.k_cap, bt.root_stride,
                    bt.d_job_nroots, bt.d_roots, bt.d_crt32, bt.d_match_hdr);
    return check_launch();
}

status op_collide_ht(const gnfs_poly_gpu_ctx_dev &ctx, const gnfs_poly_gpu_batch_dev &bt, gpu::stream_t st) noexcept {
    if (bt.max_jobs == 0u || bt.max_prefs == 0u) return ok_status();
    const auto nst = static_cast<native_stream_t>(st);
    const dim3 grid(bt.max_prefs, bt.max_jobs, 1u);
    const dim3 block(256u, 1u, 1u);

    if (ctx.ht_bits <= 12u) {
        if (ctx.pos_iv_only) {
            SBN4_GPU_LAUNCH_T2(p2_collide_ht_kernel, 12u, true, grid, block, 0u, nst, bt.d_jobs, bt.d_n_jobs,
                               bt.d_job_nroots, bt.d_roots, bt.d_crt32, ctx.deg, ctx.k_cap, bt.root_stride, ctx.umax,
                               bt.d_match_hdr, bt.d_matches, bt.match_cap);
        } else {
            SBN4_GPU_LAUNCH_T2(p2_collide_ht_kernel, 12u, false, grid, block, 0u, nst, bt.d_jobs, bt.d_n_jobs,
                               bt.d_job_nroots, bt.d_roots, bt.d_crt32, ctx.deg, ctx.k_cap, bt.root_stride, ctx.umax,
                               bt.d_match_hdr, bt.d_matches, bt.match_cap);
        }
    } else {
        if (ctx.pos_iv_only) {
#if SBN4_GPU_CUDA
            cuda_prefer_max_shared_poly<13u, true>();
#endif
            SBN4_GPU_LAUNCH_T2(p2_collide_ht_kernel, 13u, true, grid, block, 0u, nst, bt.d_jobs, bt.d_n_jobs,
                               bt.d_job_nroots, bt.d_roots, bt.d_crt32, ctx.deg, ctx.k_cap, bt.root_stride, ctx.umax,
                               bt.d_match_hdr, bt.d_matches, bt.match_cap);
        } else {
#if SBN4_GPU_CUDA
            cuda_prefer_max_shared_poly<13u, false>();
#endif
            SBN4_GPU_LAUNCH_T2(p2_collide_ht_kernel, 13u, false, grid, block, 0u, nst, bt.d_jobs, bt.d_n_jobs,
                               bt.d_job_nroots, bt.d_roots, bt.d_crt32, ctx.deg, ctx.k_cap, bt.root_stride, ctx.umax,
                               bt.d_match_hdr, bt.d_matches, bt.match_cap);
        }
    }
    return check_launch();
}

}  // namespace

const gnfs_poly_gpu_ops &gnfs_poly_gpu_default_ops() noexcept {
    static constexpr gnfs_poly_gpu_ops kOps = {
        &op_select_sq_jobs,
        &op_lift_roots_crt,
        &op_collide_ht,
    };
    return kOps;
}

}  // namespace sbn4::factor::gnfs
