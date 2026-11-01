// SPDX-License-Identifier: LGPL-3.0-or-later
// The prime sieve (sieve/prime_sieve.hpp; docs/design/sieve.md section 4).
#include "sieve/prime_sieve.hpp"
#include "common/check.hpp"
#include "gen/sieve_wheel.hpp"
#include <algorithm>
#include <cstring>
#include <immintrin.h>

namespace sbn4::sieve {
namespace {
using namespace gen;
using u128 = unsigned __int128;

constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }
constexpr uint64_t ceil_div(uint64_t a, uint64_t b) noexcept { return a / b + (a % b != 0); }
uint64_t isqrt(uint64_t n) noexcept {
    uint64_t r = uint64_t(__builtin_sqrt(double(n)));
    while (r && u128(r) * r > n) --r;
    while (u128(r + 1) * (r + 1) <= n) ++r;
    return r;
}
uint64_t pow2_at_least(uint64_t n) noexcept { uint64_t p = 1; while (p < n) p <<= 1; return p; }
unsigned log2_of(uint64_t p) noexcept { return unsigned(__builtin_ctzll(p)); }

// The primes below 7 and those the pre-sieve clears (7 .. 163): added back where the range holds them.
constexpr uint16_t small_primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
                                     79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163};
constexpr uint64_t first_sieving_prime = 167;   // the first prime above the pre-sieve

// m mod 30 -> its position among the wheel 30 multipliers (W order, 1 as 31: position 7), or 8 when not coprime;
// m mod 210 -> its position among wheel210_multiplier (1 as 211: 47), or 48.
struct residues {
    uint8_t pos30[30], next30[30], cls[30];
    uint8_t pos210[210], next210[210];
    constexpr residues() noexcept : pos30{}, next30{}, cls{}, pos210{}, next210{} {
        for (unsigned m = 0; m < 30; ++m) {
            pos30[m] = 8, cls[m] = 8;
            for (unsigned k = 0; k < 8; ++k) {
                if (wheel_offset[k] % 30 == m) pos30[m] = uint8_t(k);
                if (prime_residue[k] == m) cls[m] = uint8_t(k);
            }
        }
        for (unsigned m = 0; m < 30; ++m) {   // steps to the next m' >= m coprime to 30
            unsigned d = 0;
            while (pos30[(m + d) % 30] == 8) ++d;
            next30[m] = uint8_t(d);
        }
        for (unsigned m = 0; m < 210; ++m) {
            pos210[m] = 48;
            for (unsigned k = 0; k < 48; ++k)
                if (wheel210_multiplier[k] % 210 == m) pos210[m] = uint8_t(k);
        }
        for (unsigned m = 0; m < 210; ++m) {
            unsigned d = 0;
            while (pos210[(m + d) % 210] == 48) ++d;
            next210[m] = uint8_t(d);
        }
    }
};
constexpr residues rs{};
// bit b of a 64-bit sieve word stands for 30 (b / 8) + wheel_offset[b % 8] past the word's first number
struct word_offsets {
    uint8_t v[64];
    constexpr word_offsets() noexcept : v{} {
        for (unsigned b = 0; b < 64; ++b) v[b] = uint8_t(30 * (b / 8) + wheel_offset[b % 8]);
    }
    constexpr uint8_t operator[](unsigned b) const noexcept { return v[b]; }
};
constexpr word_offsets word_offset{};

struct small_entry {
    uint32_t s, i;
    uint8_t j, c, pad[2];
};
using medium_entry = small_entry;   // the same kernel over the whole segment (L2) instead of per L1 chunk
struct big_entry {
    uint32_t s;
    uint32_t iw;   // byte index within its segment << 9 | wheel 210 entry
};
// The big primes' buckets: blocks of 8 KiB aligned to their size, the first entry's room their link to the block
// filled before (or the free list's next); a ring slot holds its newest block's next free entry, so an empty slot
// (nullptr) and a full block (the pointer at the block's end) are both a multiple of the block size (primesieve's
// Bucket test by alignment).
constexpr uint64_t block_bytes = 8192;
constexpr uint32_t bucket_entries = block_bytes / sizeof(big_entry) - 1;   // 1023
struct block_link {
    block_link *next;
};
static_assert(sizeof(block_link) == sizeof(big_entry));

// The geometry of one rank's sieve and its byte layout in a frame (the query's quote, the rank's takes).
struct geometry {
    uint64_t bytes, chunk, max_small, max_medium, ring_slots, pool_blocks;
    uint64_t nsmall, nmedium;           // capacities of the lists
    uint64_t src_bytes, src_small, tiny_max, tiny_count;   // the nested source of sieving primes
    uint64_t frame;                     // the rank's bytes
};

geometry layout(uint64_t sqrt_b, uint64_t span) noexcept {
    geometry g{};
    // the segment: 2 sqrt(b) bytes (primesieve's FACTOR_SIEVESIZE) between 256 KiB and the L2, never past the range;
    // a power of two whenever big primes are crossed (their buckets index segments by a shift)
    constexpr uint64_t l1 = 48 << 10, l2 = 1 << 20;
    const uint64_t want = std::max<uint64_t>(align64(span / 30 + 2), 64);
    g.bytes = std::min<uint64_t>(want, std::min(l2, std::max<uint64_t>(256 << 10, align64(2 * sqrt_b))));   // at least 256 KiB (measured: [0, 10^8 .. 10^10))
    g.chunk = std::min<uint64_t>(32 << 10, g.bytes);
    g.max_small = std::min<uint64_t>(sqrt_b, l1 / 5);                 // primesieve's FACTOR_ERATSMALL 0.2 of the L1
    g.max_medium = std::min<uint64_t>(sqrt_b, 3 * g.bytes);           // FACTOR_ERATMEDIUM 3 of the segment
    if (sqrt_b > g.max_medium) {
        g.bytes = std::max<uint64_t>(64, pow2_at_least(g.bytes) >> (pow2_at_least(g.bytes) > g.bytes ? 1 : 0));
        g.chunk = std::min<uint64_t>(32 << 10, g.bytes);
        g.max_medium = std::min<uint64_t>(sqrt_b, 3 * g.bytes);
    }
    g.nsmall = prime_count_upper(g.max_small);
    g.nmedium = prime_count_upper(g.max_medium);
    if (sqrt_b > g.max_medium) {
        // the farthest a big prime's next multiple lands: 10 p numbers ahead, p <= sqrt_b
        const uint64_t ahead = (10 * sqrt_b / 30 + 2 + g.bytes) / g.bytes + 2;
        g.ring_slots = pow2_at_least(ahead);
        const uint64_t entries = prime_count_upper(sqrt_b);
        g.pool_blocks = ceil_div(entries, bucket_entries) + g.ring_slots + 2;
    }
    // the source: sieving primes from first_sieving_prime to sqrt_b, its own sieving primes up to isqrt(sqrt_b)
    g.tiny_max = isqrt(sqrt_b);
    g.tiny_count = prime_count_upper(g.tiny_max);
    g.src_bytes = 32 << 10;
    g.src_small = g.tiny_count;
    g.frame = align64(g.bytes) + align64(g.nsmall * sizeof(small_entry)) + 2 * align64(g.nmedium * sizeof(medium_entry)) +
              align64(g.ring_slots * sizeof(void *)) + g.pool_blocks * block_bytes + block_bytes + align64(g.src_bytes) +
              align64(g.src_small * sizeof(small_entry)) + align64(g.tiny_count * sizeof(uint32_t)) +
              align64(g.tiny_max / 8 + 8) + 8 * 64;
    return g;
}

// Pre-sieve sieve[0 .. align64(n)) (the bytes past n up to the next 64 are written too: the next chunk's, which its
// own pre-sieve rewrites, or the array's slack), the numbers from low + 7 (low a multiple of 30): the AND of the pattern
// tables, 64 bytes at a time from each table's offset (every table holds its period plus 64 bytes, every period is
// above 64: one wrap per step), in two passes of half the tables (their offsets stay in registers).
template <unsigned K0, unsigned K1>
[[gnu::always_inline]] inline void presieve_pass(uint8_t *sieve, size_t blocks, const uint32_t *off0) noexcept {
    uint32_t off[K1 - K0];
    for (unsigned k = 0; k < K1 - K0; ++k) off[k] = off0[K0 + k];
    for (size_t b = 0; b < blocks; ++b) {
        __m512i v = K0 == 0 ? _mm512_set1_epi8(-1) : _mm512_load_si512(sieve + 64 * b);
#pragma clang loop unroll(full)
        for (unsigned k = 0; k < K1 - K0; ++k) {
            v = _mm512_and_si512(v, _mm512_loadu_si512(presieve_table[K0 + k] + off[k]));
            const uint32_t next = off[k] + 64, period = presieve_period[K0 + k];
            off[k] = next >= period ? next - period : next;
        }
        _mm512_store_si512(sieve + 64 * b, v);
    }
}
void presieve(uint8_t *sieve, size_t n, uint64_t low) noexcept {
    const uint64_t at = low / 30;
    uint32_t off[presieve_tables];
    for (unsigned k = 0; k < presieve_tables; ++k) off[k] = uint32_t(at % presieve_period[k]);
    const size_t blocks = (n + 63) / 64;
    constexpr unsigned half = presieve_tables / 2;
    presieve_pass<0, half>(sieve, blocks, off);
    presieve_pass<half, presieve_tables>(sieve, blocks, off);
}

// One segmented sieve: [low, stop) in segments of g.bytes bytes (low a multiple of 30).
struct erat {
    uint64_t bytes = 0, chunk = 0, max_small = 0, max_medium = 0;
    unsigned log2_bytes = 0;
    uint64_t low = 0, stop = 0;
    uint8_t *sieve = nullptr;
    small_entry *small = nullptr;
    uint64_t nsmall = 0;
    medium_entry *medium = nullptr, *medium_next = nullptr;   // sorted by kernel case (8 c + j), and the scatter target
    uint64_t nmedium = 0;
    bool medium_sorted = false;
    big_entry **ring = nullptr;
    uint64_t ring_mask = 0, ring_base = 0;
    block_link *free_list = nullptr;

    big_entry *new_block(block_link *previous) noexcept {
        block_link *b = free_list;
        SBN4_INVARIANT(b, "prime sieve: a bucket block within the quoted pool");
        free_list = b->next;
        b->next = previous;
        return reinterpret_cast<big_entry *>(b) + 1;
    }
    void push(uint64_t slot, big_entry e) noexcept {
        big_entry *&c = ring[slot & ring_mask];
        if ((uintptr_t(c) & (block_bytes - 1)) == 0)   // empty, or its block full
            c = new_block(c ? reinterpret_cast<block_link *>(reinterpret_cast<uint8_t *>(c) - block_bytes) : nullptr);
        *c++ = e;
    }
    // A sieving prime p (first_sieving_prime <= p, p^2 < stop), added in increasing order while the segment that
    // holds p^2 (or a later one) is the current one.
    [[gnu::always_inline]] void add(uint64_t p) noexcept {
        const uint64_t start = std::max(p * p, low + 7);
        uint64_t m = (start - 1) / p + 1;   // the first multiplier: one division (start >= 7)
        if (p > max_medium) {   // big: most fall past the range (a window high up), so that test first
            const unsigned r = unsigned(m % 210), d = rs.next210[r];
            m += d;
            const u128 q = u128(m) * p;
            if (q >= stop) return;
            const uint64_t byte = uint64_t(q - low - 7) / 30;   // q - low < 2^64: a 64-bit division
            const uint32_t w = rs.cls[p % 30] * 48 + rs.pos210[(r + d) % 210];
            push(ring_base + (byte >> log2_bytes), {uint32_t(p / 30), uint32_t((byte & (bytes - 1)) << 9 | w)});
            return;
        }
        const unsigned r = unsigned(m % 30), d = rs.next30[r];
        m += d;
        const u128 q = u128(m) * p;
        if (q >= stop) return;
        const small_entry e{uint32_t(p / 30), uint32_t(uint64_t(q - low - 7) / 30), rs.pos30[(r + d) % 30],
                            uint8_t(rs.cls[p % 30]), {0, 0}};
        if (p <= max_small) small[nsmall++] = e;
        else medium[nmedium++] = e;
    }
    void cross_segment(uint64_t n) noexcept {   // the current segment's first n bytes
        for (uint64_t c0 = 0; c0 < n; c0 += chunk) {
            const uint64_t cn = std::min(chunk, n - c0);
            presieve(sieve + c0, cn, low + 30 * c0);
            for (uint64_t k = 0; k < nsmall; ++k) {
                auto &e = small[k];
                size_t i = e.i;
                unsigned j = e.j;
                small_cross(sieve + c0, cn, e.s, i, j, e.c);
                e.i = uint32_t(i), e.j = uint8_t(j);
            }
        }
        if (nmedium) {
            // primesieve's EratMedium idea: the primes in the order of their kernel case, so the case dispatch repeats
            // (a medium prime crosses only a few multiples per segment); then a counting sort by the next case
            uint32_t count[64] = {};
            for (uint64_t k = 0; k < nmedium; ++k) {
                auto &e = medium[k];
                size_t i = e.i;
                unsigned j = e.j;
                small_cross(sieve, n, e.s, i, j, e.c);
                e.i = uint32_t(i), e.j = uint8_t(j);
                ++count[e.c * 8 + j];
            }
            uint32_t at[64];
            for (unsigned k = 0, sum = 0; k < 64; ++k) at[k] = sum, sum += count[k];
            for (uint64_t k = 0; k < nmedium; ++k) medium_next[at[medium[k].c * 8 + medium[k].j]++] = medium[k];
            std::swap(medium, medium_next);
        }
        if (ring) {
            big_entry *&head = ring[ring_base & ring_mask];
            while (big_entry *c = head) {
                head = nullptr;   // entries landing in this segment again start a new list
                while (c) {
                    auto *b = reinterpret_cast<block_link *>((uintptr_t(c) - 1) & ~uintptr_t(block_bytes - 1));
                    for (const big_entry *e = reinterpret_cast<big_entry *>(b) + 1; e != c; ++e) {
                        const uint64_t i = e->iw >> 9;
                        const uint32_t w = e->iw & 511;
                        const auto &t = wheel210[w];
                        sieve[i] &= t.mask;
                        const uint64_t next = i + t.gap * uint64_t(e->s) + t.correct;
                        push(ring_base + (next >> log2_bytes), {e->s, uint32_t((next & (bytes - 1)) << 9 | t.next)});
                    }
                    block_link *prev = b->next;   // a full block: its next free entry is its end
                    b->next = free_list, free_list = b;
                    c = prev ? reinterpret_cast<big_entry *>(reinterpret_cast<uint8_t *>(prev) + block_bytes) : nullptr;
                }
            }
        }
    }
    void advance() noexcept {
        low += 30 * bytes;
        ++ring_base;
    }
};

// The sieving primes in increasing order from first_sieving_prime, by a nested erat whose own sieving primes (up to
// isqrt(sqrt_b)) come from a plain sieve.
struct source {
    erat e;
    uint64_t limit = 0;   // primes up to this
    uint64_t word = 0, bits = 0, nwords = 0;
    bool done = false;
    uint64_t *tinyp = nullptr;
    uint32_t *tiny = nullptr;
    uint64_t ntiny = 0, next_tiny = 0;
    void segment() noexcept {
        if (e.low >= e.stop) { done = true; return; }
        const uint64_t high = std::min<uint64_t>(e.stop, e.low + 30 * e.bytes + 2);
        while (next_tiny < ntiny && uint64_t(tiny[next_tiny]) * tiny[next_tiny] < high) e.add(tiny[next_tiny++]);
        const uint64_t n = std::min<uint64_t>(e.bytes, (high - e.low) / 30 + 1);
        e.cross_segment(n);
        mask(n);
        nwords = ceil_div(n, 8);
        word = 0;
        bits = load(0);
    }
    void mask(uint64_t n) noexcept {   // clear the bits >= stop (in the last two bytes) and the bytes past n to the next word
        for (uint64_t i = n >= 2 ? n - 2 : 0; i < n; ++i)
            for (unsigned b = 0; b < 8; ++b)
                if (e.low + 30 * i + wheel_offset[b] >= e.stop) e.sieve[i] &= uint8_t(~(1u << b));
        for (uint64_t i = n; i % 8; ++i) e.sieve[i] = 0;
    }
    uint64_t load(uint64_t w) const noexcept { uint64_t x; std::memcpy(&x, e.sieve + 8 * w, 8); return x; }
    // the next sieving prime, 0 when there is none
    uint64_t next() noexcept {
        for (;;) {
            if (done) return 0;
            while (!bits && ++word < nwords) bits = load(word);
            if (bits) {
                const unsigned t = unsigned(__builtin_ctzll(bits));
                bits &= bits - 1;
                return e.low + 30 * (8 * word + t / 8) + wheel_offset[t % 8];
            }
            e.advance();
            segment();
        }
    }
};

// Count the set bits of sieve[0 .. n) after clearing those below `from` and from `to` on (numbers low + 30 i + W[b]).
uint64_t count_bits(uint8_t *sieve, uint64_t n, uint64_t low, uint64_t from, uint64_t to) noexcept {
    for (uint64_t i : {uint64_t(0), uint64_t(1)})
        if (i < n)
            for (unsigned b = 0; b < 8; ++b)
                if (low + 30 * i + wheel_offset[b] < from) sieve[i] &= uint8_t(~(1u << b));
    for (uint64_t i = n >= 2 ? n - 2 : 0; i < n; ++i)
        for (unsigned b = 0; b < 8; ++b)
            if (low + 30 * i + wheel_offset[b] >= to) sieve[i] &= uint8_t(~(1u << b));
    uint64_t c = 0, i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t x; std::memcpy(&x, sieve + i, 8); c += uint64_t(__builtin_popcountll(x)); }
    for (; i < n; ++i) c += uint64_t(__builtin_popcount(sieve[i]));
    return c;
}

// One rank: [from, to) with to <= b of the plan (the sieving primes up to isqrt(to - 1)).
struct rank_job {
    const prime_sieve_plan *plan;
    uint8_t *base;   // the ranks' frames, rank r at base + r * plan.rank_bytes
    uint64_t from[64 + 1];
    uint64_t count[64];
    uint64_t *out = nullptr;
    uint64_t cap = 0, written = 0;
};

uint64_t sieve_range(const prime_sieve_plan &p, uint8_t *mem, uint64_t from, uint64_t to, uint64_t *out, uint64_t cap,
                     uint64_t &written) noexcept {
    if (from >= to) return 0;
    const uint64_t sqrt_to = isqrt(to - 1);
    const geometry g = layout(p.sqrt_b, p.b - p.a);
    frame f(mem, p.rank_bytes);
    erat E;
    E.bytes = g.bytes, E.chunk = g.chunk, E.max_small = g.max_small, E.max_medium = g.max_medium;
    E.log2_bytes = log2_of(pow2_at_least(g.bytes));
    const uint64_t first = std::max<uint64_t>(from, 7);
    E.low = first >= 7 ? (first - 7) / 30 * 30 : 0;
    E.stop = to;
    E.sieve = static_cast<uint8_t *>(f.take(align64(g.bytes) + 64, 64));
    E.small = static_cast<small_entry *>(f.take(align64(g.nsmall * sizeof(small_entry)) + 64, 64));
    E.medium = static_cast<medium_entry *>(f.take(align64(g.nmedium * sizeof(medium_entry)) + 64, 64));
    E.medium_next = static_cast<medium_entry *>(f.take(align64(g.nmedium * sizeof(medium_entry)) + 64, 64));
    if (g.ring_slots) {
        E.ring = static_cast<big_entry **>(f.take(align64(g.ring_slots * sizeof(void *)), 64));
        std::fill(E.ring, E.ring + g.ring_slots, nullptr);
        E.ring_mask = g.ring_slots - 1;
        auto *pool = static_cast<uint8_t *>(f.take(g.pool_blocks * block_bytes, block_bytes));
        for (uint64_t k = g.pool_blocks; k-- > 0;) {
            auto *b = reinterpret_cast<block_link *>(pool + k * block_bytes);
            b->next = E.free_list, E.free_list = b;
        }
    }
    // the source of sieving primes [first_sieving_prime, sqrt_to]
    source S;
    S.limit = sqrt_to;
    if (sqrt_to >= first_sieving_prime) {
        // tiny primes (above 163, up to isqrt(sqrt_to)) by a plain sieve of odd numbers
        const uint64_t tmax = isqrt(sqrt_to);
        uint8_t *odd = static_cast<uint8_t *>(f.take(align64(tmax / 8 + 8), 64));
        std::memset(odd, 0, tmax / 8 + 8);   // bit k: 2k + 1 composite
        S.tiny = static_cast<uint32_t *>(f.take(align64(g.tiny_count * sizeof(uint32_t)) + 64, 64));
        for (uint64_t k = 1; 2 * k + 1 <= tmax; ++k)
            if (!(odd[k / 8] >> (k % 8) & 1)) {
                const uint64_t q = 2 * k + 1;
                if (q >= first_sieving_prime) S.tiny[S.ntiny++] = uint32_t(q);
                for (uint64_t x = q * q; x <= tmax; x += 2 * q) odd[(x / 2) / 8] |= uint8_t(1u << ((x / 2) % 8));
            }
        S.e.bytes = g.src_bytes, S.e.chunk = std::min<uint64_t>(32 << 10, g.src_bytes);
        S.e.max_small = UINT64_MAX, S.e.max_medium = UINT64_MAX;
        S.e.low = (first_sieving_prime - 7) / 30 * 30;
        S.e.stop = sqrt_to + 1;
        S.e.sieve = static_cast<uint8_t *>(f.take(align64(g.src_bytes) + 64, 64));
        S.e.small = static_cast<small_entry *>(f.take(align64(g.src_small * sizeof(small_entry)) + 64, 64));
        S.segment();
        // the source's first byte holds 157, 161, 163 (low 150): skip numbers below first_sieving_prime
    } else S.done = true;
    uint64_t sp = S.done ? 0 : S.next();
    while (sp && sp < first_sieving_prime) sp = S.next();
    uint64_t total = 0;
    while (E.low < to) {
        const uint64_t high = std::min<uint64_t>(to, E.low + 30 * E.bytes + 2);
        if (high - 1 < E.low + 7) break;   // only low .. low + 6 left: none coprime to 30 (low + 1 sits in the last byte)
        while (sp && u128(sp) * sp < high) E.add(sp), sp = S.next();
        const uint64_t n = std::min<uint64_t>(E.bytes, (high - 1 - E.low - 7) / 30 + 1);
        E.cross_segment(n);
        if (out) {
            // generation: clear the edges and the bytes past n to the next word, then decode a word at a time (bit b
            // of the word at byte 8 w: low + 240 w + word_offset[b])
            count_bits(E.sieve, n, E.low, from, to);
            for (uint64_t i = n; i % 8; ++i) E.sieve[i] = 0;
            const uint64_t words = ceil_div(n, 8);
            const __m512i offsets = _mm512_loadu_si512(word_offset.v);
            for (uint64_t w = 0; w < words; ++w) {
                uint64_t x;
                std::memcpy(&x, E.sieve + 8 * w, 8);
                const uint64_t base = E.low + 240 * w;
                if (written + 64 <= cap) {
                    // the set bits' offsets compressed to the front (VBMI2), 8 at a time widened and added to the base
                    // (stores past the count land in the room the next word overwrites)
                    const __m512i picked = _mm512_maskz_compress_epi8(x, offsets);
                    const unsigned c = unsigned(__builtin_popcountll(x));
                    const __m512i vb = _mm512_set1_epi64(int64_t(base));
                    alignas(64) uint8_t lane[64];
                    _mm512_store_si512(lane, picked);
                    for (unsigned k = 0; k < c; k += 8) {
                        const __m512i v = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(lane + k)));
                        _mm512_storeu_si512(out + written + k, _mm512_add_epi64(v, vb));
                    }
                    written += c;
                } else
                    for (; x; x &= x - 1, ++written)
                        if (written < cap) out[written] = base + word_offset[__builtin_ctzll(x)];
            }
            total = written;
        } else total += count_bits(E.sieve, n, E.low, from, to);
        E.advance();
    }
    return total;
}

uint64_t small_in(uint64_t a, uint64_t b, uint64_t *out, uint64_t cap, uint64_t &written) noexcept {
    uint64_t c = 0;
    for (uint16_t q : small_primes)
        if (q >= a && q < b) {
            if (out && written < cap) out[written] = q;
            if (out) ++written;
            ++c;
        }
    return c;
}

void rank_fn(void *ctx, unsigned r, unsigned) {
    auto &j = *static_cast<rank_job *>(ctx);
    uint64_t w = 0;
    j.count[r] = sieve_range(*j.plan, j.base + r * j.plan->rank_bytes, j.from[r], j.from[r + 1], nullptr, 0, w);
}

}  // namespace

uint64_t prime_count_upper(uint64_t x) noexcept {
    if (x < 2) return 0;
    if (x < 64) return x / 2 + 2;
    const double lx = __builtin_log(double(x));
    return uint64_t(1.25506 * double(x) / lx) + 16;
}

status prime_sieve_query(uint64_t a, uint64_t b, const prime_limits &lim, prime_sieve_plan &p) noexcept {
    p = prime_sieve_plan{};
    if (b > UINT64_MAX - (uint64_t(1) << 34)) {
        status s;
        s.c = code::unsupported;
        s.about = subject::size_limit;
        s.value = 1;
        return s;
    }
    p.a = a, p.b = std::max(a, b);
    p.sqrt_b = p.b > 1 ? isqrt(p.b - 1) : 0;
    const geometry g = layout(p.sqrt_b, p.b - p.a);
    p.segment_bytes = g.bytes, p.chunk_bytes = g.chunk, p.max_small = g.max_small, p.max_medium = g.max_medium;
    p.ring_slots = g.ring_slots, p.pool_blocks = g.pool_blocks;
    p.rank_bytes = align64(g.frame);
    const uint64_t span = p.b - p.a, per_rank_min = uint64_t(1) << 22;   // a rank: a few segments at least
    unsigned w = std::max(1u, std::min(lim.threads, 64u));
    if (span / per_rank_min < w) w = unsigned(std::max<uint64_t>(1, span / per_rank_min));
    p.width = w;
    p.frame_bytes = p.rank_bytes * w + 64;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) {
        status s;
        s.c = code::insufficient;
        s.about = subject::memory_bytes;
        s.needed = p.rank_bytes + 64;
        s.limit = lim.memory_bytes;
        return s;
    }
    return ok_status();
}

uint64_t prime_sieve_count(const prime_sieve_plan &p, const exec &e) noexcept {
    uint64_t w = 0;
    uint64_t total = small_in(p.a, p.b, nullptr, 0, w);
    if (p.b <= first_sieving_prime - 4) return total;
    frame_scope scope(e.stack);
    uint8_t *base = static_cast<uint8_t *>(e.stack.take(p.rank_bytes * p.width, 64));
    const unsigned width = std::min<unsigned>(p.width, e.team.t ? e.team.width : 1);
    const uint64_t lo = std::max<uint64_t>(p.a, 7);
    if (lo >= p.b) return total;
    if (width <= 1) {
        uint64_t written = 0;
        return total + sieve_range(p, base, lo, p.b, nullptr, 0, written);
    }
    rank_job j{&p, base, {}, {}, nullptr, 0, 0};
    const uint64_t span = p.b - lo;
    for (unsigned r = 0; r <= width; ++r) j.from[r] = r == width ? p.b : lo + uint64_t(u128(span) * r / width);
    team_run(team_part(e.team, 0, width), rank_fn, &j);
    for (unsigned r = 0; r < width; ++r) total += j.count[r];
    return total;
}

uint64_t prime_sieve_generate(const prime_sieve_plan &p, const exec &e, uint64_t *out, uint64_t cap) noexcept {
    uint64_t written = 0;
    // the small primes come first: those below 7 and the pre-sieved ones lie below every sieved number >= 167
    const uint64_t below = std::min<uint64_t>(p.b, first_sieving_prime);
    small_in(p.a, below, out, cap, written);
    if (p.b <= first_sieving_prime) return written;
    frame_scope scope(e.stack);
    uint8_t *base = static_cast<uint8_t *>(e.stack.take(p.rank_bytes, 64));
    const uint64_t lo = std::max<uint64_t>(p.a, first_sieving_prime);
    sieve_range(p, base, lo, p.b, out, cap, written);
    return written;
}

}  // namespace sbn4::sieve
