// SPDX-License-Identifier: LGPL-3.0-or-later
// Target-agnostic GPU GNFS Stage-1 Kleinjung (2008) polynomial selection kernel ABI and Level-2 ops table.
// Safe to include in BOTH device translation units (*.gpu.cpp compiled for AMDGCN/NVPTX) and pure host C++.
#pragma once
#include "common/status.hpp"
#include "gpu/runtime.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

inline constexpr uint32_t kPolyGpuMaxSqPool = 64u;
inline constexpr uint32_t kPolyGpuMaxK = 4u;
inline constexpr uint32_t kPolyGpuMaxDeg = 5u;

// 64-byte cache-line-aligned precomputed prime metadata for pure 32-bit Montgomery d-th roots & Hensel lifting.
// Valid for all odd primes 5 <= p <= 46340 (p^2 < 2^31).
struct alignas(16) gnfs_poly_prime_meta {
    uint32_t p;
    uint32_t p2;
    uint32_t p_pinv;    // -p^{-1} mod 2^32
    uint32_t p_r1;      // 2^32 mod p
    uint32_t p_r2;      // 2^64 mod p
    uint32_t p2_pinv;   // -p2^{-1} mod 2^32
    uint32_t p2_r1;     // 2^32 mod p2
    uint32_t p2_r2;     // 2^64 mod p2
    uint32_t n_mod_p;   // N mod p
    uint32_t n_mod_p2;  // N mod p^2
    uint32_t zeta;      // primitive d-th root of unity mod p (in standard form) when p == 1 (mod d), else 1
    uint32_t e_root;    // precomputed exponent: d^-1 mod(p-1) | (k*t+1)/d | (p+1)/4 | (t+1)/2
    uint32_t kt_exp;    // AMM/TS auxiliary exponent k*t (mode 2) or t (mode 4)
    uint32_t nrr_t_m;   // g^t mod p in Montgomery form mod p (order d^s for mode 2, 2^s for mode 4)
    uint16_t s_exp;     // v_d(p-1) for mode 1/2, v_2(p-1) for mode 4
    uint16_t mode;      // 0: gcd(d,p-1)=1, 1: d in {3,5} s=1, 2: d in {3,5} s>=2 AMM, 3: d=4 p=3(4), 4: d=4 p=1(4) TS
    uint32_t pad;
};
static_assert(sizeof(gnfs_poly_prime_meta) == 64u, "gnfs_poly_prime_meta must be 64 bytes");

// 48-byte descriptor for one leading coefficient ad in a GPU batch.
struct alignas(16) gnfs_poly_ad_desc {
    uint64_t m0_w[4];  // exact floor((d^d * ad^(d-1) * N)^(1/d)) up to 256 bits
    double m0_d;       // double approximation of m0
    uint32_t ad;
    uint32_t pad;
};
static_assert(sizeof(gnfs_poly_ad_desc) == 48u, "gnfs_poly_ad_desc must be 48 bytes");

// One (ad, special-q tuple) collision job emitted by P0 and consumed by P1 & P2.
struct alignas(16) gnfs_poly_job {
    uint64_t q;
    uint64_t Q2;
    uint64_t crt_term[kPolyGpuMaxK][kPolyGpuMaxDeg];  // exact CRT summands < Q2 (k * deg entries)
    uint32_t ad_idx;
    uint32_t k;     // 0 => direct q=1 2-prime collision; 1..4 => k-factor special-q product
    uint16_t si[kPolyGpuMaxK];
    uint32_t pad[2];
};

// 16-byte flattened lifted prime root loaded in one 128-bit transaction in P2.
struct alignas(16) gnfs_poly_root_entry {
    uint32_t p2;
    uint32_t bu;  // (r[j] * q^{-2}) mod p^2 (or r[j] when k == 0)
    uint32_t p;
    uint32_t pi;
};
static_assert(sizeof(gnfs_poly_root_entry) == 16u, "gnfs_poly_root_entry must be 16 bytes");

// 32-byte exact collision match emitted by P2 into pinned/unified host ring.
struct alignas(8) gnfs_poly_match_rec {
    uint64_t q;
    uint64_t rq;
    uint32_t ad_idx;
    int32_t iv;
    uint16_t p1;
    uint16_t p2;
    uint32_t pad;
};
static_assert(sizeof(gnfs_poly_match_rec) == 32u, "gnfs_poly_match_rec must be 32 bytes");

struct gnfs_poly_gpu_ctx_dev {
    uint32_t deg = 0;
    uint32_t d_pow_d = 0;
    uint32_t n_P = 0;
    uint32_t n_sq_pool = 0;
    uint32_t umax = 0;       // P_hi^2 < 2^31
    uint32_t k_cap = 0;
    uint32_t k_prod_lim = 0;
    uint32_t ht_bits = 13u;  // 12 (4096 slots, 16KB) or 13 (8192 slots, 32KB)
    bool pos_iv_only = true;
    bool enable_q1 = false;
    double p12_est = 0.0;
    double l_max_d = 0.0;

    gnfs_poly_prime_meta *d_primes = nullptr;   // [n_P]
    gnfs_poly_prime_meta *d_sq_pool = nullptr;  // [n_sq_pool]
    uint32_t *d_sq_inv_q2_m32 = nullptr;        // [n_sq_pool * n_P]: (q_si^-2 * 2^32) mod p_pi^2
};

struct gnfs_poly_gpu_batch_dev {
    uint32_t n_ad = 0;
    uint32_t q_per_ad = 1u;      // up to this many special-q k-tuples per ad
    uint32_t max_jobs = 0;       // n_ad * (q_per_ad + enable_q1)
    uint32_t max_prefs = 1u;     // deg^(k_cap - 1) (e.g. 125 for d=5, k=4; 16 for d=4, k=3)
    uint32_t root_stride = 0;    // padded max flattened roots per job (<= 8190)
    uint32_t match_cap = 0;

    gnfs_poly_ad_desc *d_ads = nullptr;        // [n_ad]
    gnfs_poly_job *d_jobs = nullptr;           // [max_jobs]
    uint32_t *d_n_jobs = nullptr;              // [1]
    uint32_t *d_job_nroots = nullptr;          // [max_jobs]
    gnfs_poly_root_entry *d_roots = nullptr;   // [max_jobs * root_stride]
    uint32_t *d_crt32 = nullptr;               // [max_jobs * (k_cap * deg) * root_stride]
    uint32_t *d_match_hdr = nullptr;           // [4]: [0]=match_cnt, [1]=match_ovf, [2]=job_ovf, [3]=root_ovf
    gnfs_poly_match_rec *d_matches = nullptr;  // [match_cap]
};

struct gnfs_poly_gpu_ops {
    status (*select_sq_jobs)(const gnfs_poly_gpu_ctx_dev &ctx, const gnfs_poly_gpu_batch_dev &bt,
                             gpu::stream_t st) noexcept = nullptr;
    status (*lift_roots_crt)(const gnfs_poly_gpu_ctx_dev &ctx, const gnfs_poly_gpu_batch_dev &bt,
                             gpu::stream_t st) noexcept = nullptr;
    status (*collide_ht)(const gnfs_poly_gpu_ctx_dev &ctx, const gnfs_poly_gpu_batch_dev &bt,
                         gpu::stream_t st) noexcept = nullptr;
};

const gnfs_poly_gpu_ops &gnfs_poly_gpu_default_ops() noexcept;

}  // namespace sbn4::factor::gnfs
