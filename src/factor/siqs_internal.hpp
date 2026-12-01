// SPDX-License-Identifier: LGPL-3.0-or-later
// Internal structures shared across siqs_poly.cpp, siqs_sieve.cpp, siqs_sqrt.cpp, and siqs.cpp.
#pragma once
#include "common/frame.hpp"
#include "core/word.hpp"
#include "factor/relations.hpp"
#include "factor/siqs.hpp"
#include "nt/word.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sbn4::factor::siqs_detail {

inline constexpr uint32_t kBlockSize = 32768u;       // 32 KB L1-resident sieve block
inline constexpr uint32_t kBlockShift = 15u;
inline constexpr uint32_t kBlockMask = kBlockSize - 1u;
inline constexpr uint32_t kMaxAFactors = 16u;        // max primes q_0 .. q_{s-1} dividing A
inline constexpr uint32_t kMaxLimbs = 18u;           // supports up to 1024b N + multiplier k
inline constexpr uint32_t kSlicePrimes = 65536u;     // max large FB primes per 16-bit bucket slice
inline constexpr uint32_t kMaxSlices = 16u;          // up to 1M large FB primes

// Resolved SIQS parameter configuration for a specific N.
struct resolved_config {
    uint32_t digits = 0;
    uint32_t bits = 0;
    uint32_t fb_size = 0;
    uint32_t sieve_half = 0;      // M, multiple of kBlockSize
    uint32_t num_blocks = 0;      // 2 * M / kBlockSize
    uint32_t spv_end = 0;         // skip sieving FB indices [0 .. spv_end), handle in trial div
    uint32_t med_end = 0;         // FB indices [spv_end .. med_end) have prime < kBlockSize
    uint32_t a_factors = 0;       // s = number of primes dividing A
    uint32_t a_fb_lo = 0;         // FB index window for choosing A factors
    uint32_t a_fb_hi = 0;
    uint64_t lp1_bound = 0;       // 1LP max prime
    uint64_t lp2_bound = 0;       // 2LP max cofactor (0 if DLP disabled)
    uint8_t sieve_thresh = 0;     // base uint8 log2 threshold
    uint8_t spv_fudge = 0;        // log2 allowance for skipped small primes
    uint8_t block_thresh[128]{};  // per-block parabola-adjusted uint8 log2 thresholds
    uint32_t target_excess = 96;
    uint32_t max_rels = 0;
    uint32_t max_a_polys = 0;
    bool use_q2 = false;          // true when kN == 1 (mod 8)
    bool use_dlp = false;
};

// Signed multi-limb integer (stack-only, up to kMaxLimbs = 18 limbs).
struct sint {
    core::limb d[kMaxLimbs];
    size_t n = 0;
    bool neg = false;

    void zero() noexcept {
        n = 0;
        neg = false;
    }
    void set_u64(uint64_t v) noexcept {
        if (v == 0) {
            zero();
        } else {
            d[0] = v;
            n = 1;
            neg = false;
        }
    }
    void set_limbs(const core::limb *src, size_t len, bool is_neg = false) noexcept {
        while (len > 0 && src[len - 1] == 0) --len;
        n = len;
        neg = len ? is_neg : false;
        if (len) std::memcpy(d, src, len * sizeof(core::limb));
    }
};

// SoA Factor Base (64-byte aligned, padded to multiple of 32 for AVX-512 kernels).
struct factor_base {
    uint32_t size = 0;            // number of FB primes (index 0 is prime 2)
    uint32_t padded_size = 0;     // (size + 31) & ~31
    uint32_t med_pad = 0;         // (med_end + 31) & ~31
    uint32_t *prime = nullptr;    // [padded_size]
    uint32_t *sqrt_kn = nullptr;  // [padded_size]: t_p = sqrt(kN) mod p (0 if p | k)
    uint32_t *pinv32 = nullptr;   // [padded_size]: p^-1 mod 2^32 for odd p
    uint64_t *barrett_m = nullptr;// [padded_size]: floor((2^64-1)/p) for fast u64 mod p
    uint8_t *logp = nullptr;      // [padded_size]: rounded log2(p)
    uint16_t *pinv16 = nullptr;   // [med_pad]: p^-1 mod 2^16 for 32-lane AVX-512 Hensel resieve
    uint16_t *qmax16 = nullptr;   // [med_pad]: floor(65535 / p) for active odd primes (0 if disabled)
    uint32_t max_prime = 0;

    // Odd FB primes dividing multiplier k (sqrt_kn == 0; skipped in sieve, checked in trial div)
    uint32_t k_fac_idx[8]{};
    uint32_t num_k_facs = 0;

    // 32-bit Hensel exact-divisibility bounds floor(0xffffffff / p) for skipped small primes [0 .. spv_end) (<= 64).
    uint32_t qmax32[64]{};

    // Large prime slice boundaries (primes >= kBlockSize partitioned into <= 65536-prime slices for 32-bit buckets).
    uint32_t num_slices = 0;
    uint32_t slice_start[kMaxSlices + 1]{};
    uint32_t slice_log_split[kMaxSlices]{};  // first index in slice where logp[i] > slice_log_base[sl]
    uint8_t slice_log_base[kMaxSlices]{};
};

// Stored A-polynomial metadata (1 record per A-polynomial = 2^(s-1) B-polynomials).
// Compact enough to reconstruct exact a and b_i for any Gray-code index `b_idx` during Sqrt.
struct a_poly_rec {
    uint32_t fb_idx[kMaxAFactors];
    uint8_t s = 0;
    uint8_t is_q2 = 0;
    uint8_t b0_plus_a = 0;        // 1 if Q2 shifted b_0 += a to enforce odd b_0
    uint8_t pad = 0;
    sint a;                       // A = prod q_j
    sint B[kMaxAFactors];         // B_0 .. B_{s-1} (positive)
};

// 32-bit packed large-prime bucket entry (CPU & future RTX 4090 GPU isomorphic):
//   bits [0..14]  : offset inside 32 KB block [0, 32768)
//   bit  15       : logp delta above slice_log_base (0 or 1)
//   bits [16..31] : fb_idx - slice_start[slice] (16-bit prime ID within slice)
inline constexpr uint32_t pack_bucket(uint32_t off, uint32_t log_hi, uint32_t idx_in_slice) noexcept {
    return (off & kBlockMask) | ((log_hi & 1u) << 15u) | (idx_in_slice << 16u);
}
inline constexpr uint32_t bucket_off(uint32_t e) noexcept { return e & kBlockMask; }
inline constexpr uint32_t bucket_log_hi(uint32_t e) noexcept { return (e >> 15u) & 1u; }
inline constexpr uint32_t bucket_idx(uint32_t e) noexcept { return e >> 16u; }

// Shared read-only & atomic state visible to all SIQS sieve workers.
struct siqs_shared {
    resolved_config cfg;
    const core::limb *n = nullptr;
    size_t nm = 0;
    uint32_t multiplier = 1;
    sint kn;                      // k * N
    sint target_a;                // ideal A ~ sqrt(2*kN)/M (or sqrt(kN/2)/M for Q2)
    factor_base fb;

    // Pre-allocated A-polynomial table (indexed by a_poly_id)
    a_poly_rec *a_polys = nullptr;
    size_t a_poly_cap = 0;
    std::atomic<size_t> a_poly_count{0};

    // Relation pool (lock-free atomic reserve)
    relation_pool pool;

    // Coordination & fast online cycle estimate
    std::atomic<uint32_t> next_a_seq{0};
    std::atomic<uint32_t> stop_flag{0};
    std::atomic<uint32_t> total_b_polys{0};
    std::atomic<uint32_t> full_rels{0};
    std::atomic<uint32_t> lp1_rels{0};
    std::atomic<uint32_t> lp2_rels{0};
    std::atomic<uint32_t> est_cycles{0};
    std::atomic<uint32_t> target_est_rels{0};

    // Optional worker sub-stage cycle accumulators (active only when caller passes `stats != nullptr`)
    bool prof_enabled = false;
    std::atomic<uint64_t> prof_poly_cycles{0};
    std::atomic<uint64_t> prof_med_cycles{0};
    std::atomic<uint64_t> prof_large_cycles{0};
    std::atomic<uint64_t> prof_tdiv_cycles{0};

    // Lock-free 33.5M-bit (4 MB) bloom-like seen set for accurate online 1LP/2LP cycle counting up to 100d+
    static constexpr uint32_t kSeenWords = 524288u;  // 524288 * 64 = 33,554,432 bits (4 MB)
    std::atomic<uint64_t> *lp_seen = nullptr;

    // Early direct factor discovery (e.g., Q(x) == 0 or lucky gcd)
    std::atomic<uint32_t> direct_factor_found{0};
    core::limb direct_factor[kMaxLimbs]{};
    size_t direct_factor_n = 0;

    uint64_t seed = 0;
};

// One buffered composite 2LP/3LP cofactor awaiting 8/16-lane AVX-512 IFMA batched splitting.
struct pending_cofact {
    nt::u128 cof;
    int32_t x;
    uint16_t b_idx;
    uint16_t fac_off;
    uint16_t fac_cnt;
    uint8_t q_neg;
    uint8_t is_q2;
};

// Per-worker scratch state (allocated out of worker's dedicated frame slice).
struct siqs_worker_buf {
    uint8_t *sieve = nullptr;         // [kBlockSize] 64-byte aligned L1 sieve block
    uint32_t *soln1 = nullptr;        // [fb.padded_size] current poly root 1 in [0, p) (or kDisabledRoot)
    uint32_t *soln2 = nullptr;        // [fb.padded_size] current poly root 2 in [0, p) (or kDisabledRoot)
    uint16_t *run1_16 = nullptr;      // [fb.med_pad] 16-bit running offset inside current 32 KB block
    uint16_t *run2_16 = nullptr;      // [fb.med_pad] 16-bit running offset inside current 32 KB block
    uint16_t *qmax16_eff = nullptr;   // [fb.med_pad] per-A-poly copy of fb.qmax16 with A-factors zeroed
    uint32_t *b_ainv = nullptr;       // [a_factors * fb.padded_size] Gray-code root step deltas (0 on disabled)
    uint8_t *is_a_fac = nullptr;      // [fb.padded_size] 1 if prime divides current A

    // Large-prime buckets: [num_slices][num_blocks] flat arrays
    uint32_t *bucket_data = nullptr;
    uint32_t *bucket_len = nullptr;   // [num_slices * num_blocks]
    uint32_t bucket_cap_per_blk = 0;

    // Survivor reports & 4 KB block bitmap for zero-division large-prime resieve
    uint16_t *reports = nullptr;      // [2048]
    uint64_t *report_bits = nullptr;  // [kBlockSize / 64 = 512] (4 KB)
    uint32_t *hit_fb = nullptr;       // [64 * 96]
    relation_rec *local_rels = nullptr;  // [512]
    uint32_t *local_fb = nullptr;     // [24576]

    // 64-slot pending composite cofactor batch (for 8/16-lane AVX-512 IFMA ECM)
    pending_cofact *pend_cof = nullptr;  // [64]
    uint32_t *pend_fb = nullptr;         // [8192]
};

// --- Multi-limb signed helpers (siqs_poly.cpp) ---
int ucmp(const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept;
size_t uadd(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept;
size_t usub(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept;
size_t umul(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept;
size_t umul_u64(core::limb *r, const core::limb *a, size_t na, uint64_t b) noexcept;
uint64_t udivmod_u64(core::limb *q, size_t &qn, const core::limb *a, size_t na, uint64_t d) noexcept;
uint64_t umod_u64(const core::limb *a, size_t na, uint64_t d) noexcept;
uint64_t umod_barrett32(const core::limb *a, size_t na, uint32_t p, uint64_t m) noexcept;
// Exact unsigned division q = a / b (assumes b | a, nb >= 1). Returns stripped qn.
size_t udivexact(core::limb *q, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept;
void sadd(sint &r, const sint &a, const sint &b) noexcept;
void ssub(sint &r, const sint &a, const sint &b) noexcept;
void smul_i64(sint &r, const sint &a, int64_t v) noexcept;
// Reconstruct signed b_i for Gray-code index `b_idx` of `ap`.
void reconstruct_b(const a_poly_rec &ap, uint32_t b_idx, sint &b_out) noexcept;

// --- Parameter selection, multiplier, FB, A-poly setup (siqs_poly.cpp) ---
resolved_config choose_siqs_config(const core::limb *n, size_t nm, const siqs_params &params) noexcept;
uint32_t choose_multiplier(const core::limb *n, size_t nm, uint32_t &direct_factor) noexcept;
status build_factor_base(siqs_shared &sh, frame &persist, const exec &e, uint32_t &direct_factor) noexcept;
bool init_a_poly_params(const siqs_shared &sh, uint32_t seq, a_poly_rec &ap, sint &b0_out) noexcept;
bool init_a_poly(const siqs_shared &sh, uint32_t seq, a_poly_rec &ap, siqs_worker_buf &wb) noexcept;

// --- Sieving & Trial Division (siqs_sieve.cpp) ---
size_t worker_buf_bytes(const siqs_shared &sh) noexcept;
void init_worker_buf(const siqs_shared &sh, frame &f, siqs_worker_buf &wb) noexcept;
// Sieve all 2^(s-1) B-polynomials for one A-polynomial `a_id` (already stored at sh.a_polys[a_id]).
void sieve_a_poly(siqs_shared &sh, uint32_t a_id, siqs_worker_buf &wb) noexcept;

// --- Square Root Extraction (siqs_sqrt.cpp) ---
status extract_factor_from_deps(const siqs_shared &sh, const uint64_t *orig_rel_parity, uint32_t num_deps,
                                const exec &e, core::limb *factor_out, factor_result &out,
                                uint32_t &deps_tried, const plan::tuning &tu) noexcept;

}  // namespace sbn4::factor::siqs_detail
