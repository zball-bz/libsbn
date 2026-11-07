// SPDX-License-Identifier: LGPL-3.0-or-later
// The polynomial value sieve (docs/design/sieve.md section 5): the factorizations of f(k) for every term k of [k0, k1)
// and every form f of a set (integer polynomials of degree 1 .. 4, each monotone on the range with values in
// [1, 2^64)), all forms in one pass.
//   - The root table (a prepared object): every prime l up to the bound with its 2-adic inverse and the roots of every
//     form modulo l, each tagged with its form (YAFU's and msieve's two roots per prime, generalized).
//   - A hit (l | f(k)) divides the term's cofactor by l as often as it goes (the inverse, exact; one multiplication
//     more tests the next power), so prime powers need no progressions of their own.
//   - Per form the primes go up to min(bound, isqrt(the form's largest value)): with the full bound what is left of a
//     value is 1 or a prime (two factors above isqrt would exceed it).
//   - Terms come a chunk at a time from a cursor on any subrange: primes below the chunk length cross a chunk in a loop,
//     the larger ones wait in buckets of the chunk their next hit falls in (sieve/buckets.hpp). Ranks sieve contiguous
//     parts with their own cursors; poly_sieve_run does that on a team.
// Contract 01/05: the query is pure and quotes exactly; prepare writes the table into the caller's storage, immutable
// afterwards and shared by any number of cursors; cursors never allocate and never fail.
#pragma once
#include "common/plan_shape.hpp"
#include "common/frame.hpp"
#include "common/status.hpp"
#include "gen/entries.hpp"
#include "team/exec.hpp"
#include <cstdint>
#include <cstring>

namespace sbn4::nt {

constexpr unsigned poly_max_forms = 16, poly_max_degree = 4;

// f(k) = c[0] + c[1] k + ... + c[degree] k^degree, c[degree] != 0, gcd of the coefficients 1 (a common factor goes
// into the caller's constant).
struct poly_form {
    int64_t c[poly_max_degree + 1];
    uint32_t degree;
    uint32_t reserved;
};
constexpr poly_form linear_form(int64_t alpha, int64_t beta) noexcept { return {{beta, alpha, 0, 0, 0}, 1, 0}; }

struct poly_sieve_spec {
    const poly_form *forms;
    unsigned count;      // 1 .. poly_max_forms
    uint64_t k0, k1;     // the terms [k0, k1), k0 < k1
    uint64_t bound;      // the primes found go up to this; 0: full factorizations
};

struct poly_sieve_limits {
    uint64_t memory_bytes = 0;   // the root table plus the larger of poly_sieve_prepare's and poly_sieve_run's frames; 0:
                                 // no limit
    unsigned threads = 1;        // poly_sieve_run's ranks at most
};

// status{unsupported, size_limit, value}: the spec is outside these limits
enum : uint32_t {
    poly_limit_forms = 401,       // count outside 1 .. 16, a degree outside 1 .. 4, a zero leading coefficient, k0 >= k1
    poly_limit_magnitude = 402,   // a value may reach 2^64 (sum |c_i| (k1 - 1)^i >= 2^64)
    poly_limit_monotone = 403,    // a form is not monotone on the range (its Taylor coefficients at an end have mixed signs)
    poly_limit_positive = 404,    // a value below 1
    poly_limit_content = 405,     // the coefficients have a common factor
};
static_assert(poly_limit_forms == spec::limit_poly_forms.id && poly_limit_magnitude == spec::limit_poly_magnitude.id &&
              poly_limit_monotone == spec::limit_poly_monotone.id && poly_limit_positive == spec::limit_poly_positive.id &&
              poly_limit_content == spec::limit_poly_content.id);

// The plan value (contract 05: typed, fixed size, every byte defined).
struct poly_sieve_plan {
    poly_form forms[poly_max_forms];      // the spec's (the unused ones zero)
    uint64_t largest[poly_max_forms];     // each form's largest value on the range
    uint64_t form_bound[poly_max_forms];  // each form's primes go up to this
    uint64_t k0, k1;
    uint64_t bound;                       // the spec's bound (0: full)
    uint64_t prime_bound;                 // the largest form_bound: the table's primes
    uint64_t table_primes;                // the table's room in primes (pi(prime_bound) at most)
    uint64_t table_bytes;                 // the root table: poly_sieve_prepare's storage
    uint64_t prepare_bytes;               // poly_sieve_prepare's frame (exec.stack)
    uint64_t chunk_terms;                 // terms per chunk (a power of two)
    uint64_t small_max;                   // primes up to this cross a chunk in a loop; above: buckets
    uint64_t ring_slots, pool_blocks;     // a cursor's buckets: chunks ahead, blocks
    uint64_t cursor_bytes;                // one cursor's storage
    uint64_t frame_bytes;                 // poly_sieve_run's frame (width cursors)
    uint64_t rank_terms;                  // poly_sieve_run: the terms of a rank's part at least
    uint32_t count;                       // forms
    uint32_t roots_per_prime;             // the sum of the degrees: a prime's room for roots
    uint32_t cap;                         // factor slots per record
    uint32_t record_bytes;
    uint32_t log2_chunk;
    uint32_t width;                       // poly_sieve_run's ranks
};
SBN4_PLAN_SHAPE(poly_sieve_plan, plan_bytes_poly_sieve);

// Pure. ok, or unsupported (size_limit, the poly_limit_* id in value), or insufficient (memory_bytes: needed = the
// ladder's last step, one rank). The budget ladder: the width the threads and the range allow, then the widest that
// fits the memory (the need of a width: the table plus the larger of its prepare and run frames).
status poly_sieve_query(const poly_sieve_spec &, const poly_sieve_limits &, poly_sieve_plan &) noexcept;

// The prepared root table: plan.table_bytes of caller storage, 64-byte aligned.
struct poly_roots {
    const void *table;
};
// Builds the table into storage (e.stack holds plan.prepare_bytes; the team's ranks share the work).
poly_roots poly_sieve_prepare(const poly_sieve_plan &, const exec &e, void *storage) noexcept;

// One chunk of terms: the factorizations of f_i(k + j) for j < terms, i < forms (read them with the accessors below;
// the record layout is the library's).
struct poly_chunk {
    uint64_t k;                // the first term
    uint32_t terms, forms;
    uint32_t record_bytes, cap;
    const uint8_t *records;
};
namespace detail {
inline const uint8_t *poly_record(const poly_chunk &c, uint32_t j, uint32_t i) noexcept {
    return c.records + (uint64_t(j) * c.forms + i) * c.record_bytes;
}
}  // namespace detail
// What is left after the primes up to the form's bound: 1, a prime with the full bound, else unfactored.
inline uint64_t poly_cofactor(const poly_chunk &c, uint32_t j, uint32_t i) noexcept {
    uint64_t v;
    std::memcpy(&v, detail::poly_record(c, j, i), 8);
    return v;
}
// The primes found (each once, in the order found) and their exponents.
inline unsigned poly_count(const poly_chunk &c, uint32_t j, uint32_t i) noexcept { return detail::poly_record(c, j, i)[8]; }
inline unsigned poly_exponent(const poly_chunk &c, uint32_t j, uint32_t i, unsigned s) noexcept {
    return detail::poly_record(c, j, i)[9 + s];
}
inline uint32_t poly_prime(const poly_chunk &c, uint32_t j, uint32_t i, unsigned s) noexcept {
    uint32_t v;
    std::memcpy(&v, detail::poly_record(c, j, i) + ((9 + c.cap + 3) & ~3u) + 4 * s, 4);
    return v;
}

// A cursor on the terms [from, to) of the plan's range, in plan.cursor_bytes of caller storage (64-byte aligned).
struct poly_cursor;
poly_cursor *poly_cursor_open(const poly_sieve_plan &, poly_roots, uint64_t from, uint64_t to, void *storage) noexcept;
// The next chunk (at most plan.chunk_terms terms, valid until the next call); false after the last.
bool poly_cursor_next(poly_cursor *, poly_chunk &) noexcept;

// Every term of the plan's range on e.team's first plan.width ranks: rank r sieves a contiguous part with its own
// cursor and calls fn(ctx, r, chunk) for its chunks in order (parts in rank order). e.stack holds plan.frame_bytes.
using poly_chunk_fn = void (*)(void *ctx, unsigned rank, const poly_chunk &);
void poly_sieve_run(const poly_sieve_plan &, poly_roots, const exec &e, poly_chunk_fn fn, void *ctx) noexcept;

}  // namespace sbn4::nt
