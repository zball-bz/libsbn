// SPDX-License-Identifier: LGPL-3.0-or-later
// AVX-512BW/VL hot kernels for SIQS sieving, Gray-code root updates, bucket scatter,
// 32 KB block threshold scanning, and 32-lane 16-bit Hensel exact-divisibility resieving.
// Zero heap allocation, zero TLS (contract 01).
#pragma once
#include <cstdint>

namespace sbn4::factor::siqs_avx512 {

// Sentinel root for disabled FB lanes (A-factors, multiplier factors, padding lanes).
// As -1 in signed int32 and UINT32_MAX in unsigned uint32, it stays strictly invariant under
// both +delta (signed `sum >= p` is false for `-1 >= p > 0`) and -delta (unsigned `UINT32_MAX < 0`
// is false), never satisfies `r < total_len`, and clamps cleanly to kDisabledMedRoot.
inline constexpr uint32_t kDisabledRoot = 0xffffffffu;
inline constexpr uint16_t kDisabledMedRoot = 0x8000u;

// Update small-prime roots soln1/soln2 in [lo, hi) (e.g. [1, spv_end)) by +/- delta (mod p) without packing.
void update_small_roots(uint32_t *soln1, uint32_t *soln2, const uint32_t *primes, const uint32_t *delta, uint32_t lo,
                        uint32_t hi, bool add_delta) noexcept;

// AVX-512 16-lane 32-bit exact Hensel divisibility resieve over skipped small primes [lo, hi) (hi <= 64).
// Given global sieve position `u_pos` in [0, 2*M), tests `p | (u_pos + p - soln)` with zero divisions.
void resieve_small_u32(uint32_t u_pos, uint32_t lo, uint32_t hi, const uint32_t *soln1, const uint32_t *soln2,
                       const uint32_t *primes, const uint32_t *pinv32, const uint32_t *qmax32, uint32_t *out_fb,
                       uint16_t &out_cnt, uint16_t max_cnt) noexcept;

// Update medium-prime roots soln1/soln2 in [lo, hi) by +/- delta (mod p) when `do_update` is true,
// and simultaneously pack them into `uint16_t run1_16/run2_16` (clamping disabled lanes to kDisabledMedRoot).
// All array pointers must be 64-byte aligned with padding headroom up to `((hi + 31) & ~31)`.
void update_and_pack_med_roots(uint32_t *soln1, uint32_t *soln2, const uint32_t *primes, const uint32_t *delta,
                               uint16_t *run1_16, uint16_t *run2_16, uint32_t lo, uint32_t hi, bool do_update,
                               bool add_delta) noexcept;

// Fused 16-lane AVX-512 Gray-code root update + 32-bit packed bucket scatter for one large-prime slice [i_lo, i_hi).
// `log_split` is the first index in [i_lo, i_hi] where `fb.logp[i] == base_log + 1` (eliminates logp[] reads).
// All array pointers must be 64-byte aligned with padding headroom up to `((i_hi + 31) & ~31)`.
void update_and_scatter_slice(uint32_t *soln1, uint32_t *soln2, const uint32_t *primes, const uint32_t *delta,
                              uint32_t log_split, uint32_t i_lo, uint32_t i_hi, uint32_t total_len,
                              uint32_t bucket_cap, uint32_t *slen, uint32_t *sdata, bool do_update,
                              bool add_delta) noexcept;

// High-throughput L1 32 KB medium-prime block sieve (updates `run1_16`/`run2_16` in place for next block).
void sieve_med_block_32k(uint8_t *sieve, const uint32_t *primes, const uint8_t *logp, uint16_t *run1_16,
                         uint16_t *run2_16, uint32_t spv_end, uint32_t med_end) noexcept;

// Fast 4x-unrolled sequential bucket drain into 32 KB L1 sieve block.
void sieve_large_bucket_32k(uint8_t *sieve, const uint32_t *bptr, uint32_t len, uint8_t base_log) noexcept;

// AVX-512BW 256-byte-stride hierarchical threshold scan of 32 KB block (`sieve` 64-byte aligned).
// Writes offsets `off` with `sieve[off] >= thresh` into `reports[0..max_reports)`. Returns report count.
uint32_t scan_block_32k(const uint8_t *sieve, uint8_t thresh, uint16_t *reports, uint32_t max_reports) noexcept;

// AVX-512BW 32-lane 16-bit Hensel exact-divisibility resieve over medium primes [spv_end, med_end).
// Given survivor block offset `off` in [0, 32768) and post-block running offsets `run1_16`/`run2_16`,
// tests `p | (run + 32768 - off)` for 32 primes per 6 instructions with zero divisions and zero false positives.
void resieve_med_32k(uint16_t off, uint32_t spv_end, uint32_t med_end, const uint16_t *run1_16,
                     const uint16_t *run2_16, const uint16_t *pinv16, const uint16_t *qmax16_eff, uint32_t *out_fb,
                     uint16_t &out_cnt, uint16_t max_cnt) noexcept;

// AVX-512 16-lane large-prime bucket resieve for a chunk of `chunk` sorted survivor offsets `reps[0..chunk)`.
// Uses direct 16-wide SIMD cmpeq when chunk <= 4 (90%+ of blocks, zero bitmap lookups) and 4x-unrolled
// 4 KB bitmap lookup when chunk >= 5. Appends matching FB IDs into `hit_fb[k * max_hits + hit_cnt[k]++]`.
void resieve_large_bucket_32k(const uint32_t *bptr, uint32_t len, uint32_t s_base, const uint16_t *reps, uint32_t chunk,
                              const uint64_t *rbits, uint32_t *hit_fb, uint16_t *hit_cnt, uint32_t max_hits) noexcept;

}  // namespace sbn4::factor::siqs_avx512
