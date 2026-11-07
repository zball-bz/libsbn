// SPDX-License-Identifier: LGPL-3.0-or-later
// The prime sieve (docs/design/sieve.md section 4): the primes of [a, b), b <= 2^64 - 1, by the segmented sieve of
// Eratosthenes on a wheel 30 bit array (8 numbers per byte), the multiples of 7 .. 163 pre-sieved from patterns, and
// the sieving primes in three classes by their hits per segment: small (the unrolled kernel per L1 chunk), medium
// (the wheel 210 per segment), big (buckets of the segments their next multiple falls in). The layout and the three
// classes follow primesieve (Kim Walisch, BSD-2-Clause); the code and its tables (src/nt/gen/sieve_wheel.hpp) are our own.
// The sieving primes come from a nested sieve of the same kind as the segments need them, so memory stays about
// pi(sqrt(b)) x 8 bytes per rank (the big primes' entries) plus the segment.
// Contract 05: the query is pure and quotes the frame exactly; counting and generation never fail.
#pragma once
#include "common/plan_shape.hpp"
#include "common/frame.hpp"
#include "common/status.hpp"
#include "team/exec.hpp"
#include <cstdint>

namespace sbn4::nt {

struct prime_limits {
    uint64_t memory_bytes = 0;   // frame bytes the call may take; 0: no limit
    unsigned threads = 1;        // ranks at most (the exec's team width bounds it at execution)
};

// The plan value (contract 05: typed, fixed size, every byte defined).
struct prime_sieve_plan {
    uint64_t a, b;               // [a, b)
    uint64_t sqrt_b;             // the largest sieving prime candidate: isqrt(b - 1)
    uint64_t segment_bytes;      // one segment's sieve array (a power of two when big primes are used)
    uint64_t chunk_bytes;        // the small primes' chunk (L1)
    uint64_t max_small;          // sieving primes up to this: the small kernel
    uint64_t max_medium;         // up to this: the wheel 210 per segment; above: buckets
    uint64_t rank_bytes;         // one rank's frame
    uint64_t frame_bytes;        // the call's frame: width x rank_bytes, alignment included
    uint64_t ring_slots;         // the big primes' segments ahead (a power of two)
    uint64_t pool_blocks;        // bucket blocks per rank
    uint32_t width;              // ranks
    uint32_t reserved;
};
SBN4_PLAN_SHAPE(prime_sieve_plan, plan_bytes_single);

// Pure: [a, b) with a <= b; unsupported when b > 2^64 - 1 - 2^34 (the segment arithmetic's headroom). The budget
// ladder: the width the threads and the range allow, then the widest whose frame fits limits.memory_bytes; insufficient
// below one rank's frame (needed: that frame).
status prime_sieve_query(uint64_t a, uint64_t b, const prime_limits &, prime_sieve_plan &) noexcept;

// The number of primes in [a, b). e.stack holds plan.frame_bytes; e.team at least plan.width ranks when width > 1.
uint64_t prime_sieve_count(const prime_sieve_plan &, const exec &e) noexcept;

// The primes of [a, b) in increasing order into out[0 .. ), at most cap of them (the rest dropped); returns how many
// there are in all (on the caller alone: generation is serial in this version).
uint64_t prime_sieve_generate(const prime_sieve_plan &, const exec &e, uint64_t *out, uint64_t cap) noexcept;

// An upper bound of pi(x) (Rosser and Schoenfeld: pi(x) < 1.25506 x / ln x for x > 1), for quotes.
uint64_t prime_count_upper(uint64_t x) noexcept;

}  // namespace sbn4::nt
