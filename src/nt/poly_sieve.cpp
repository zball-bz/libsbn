// SPDX-License-Identifier: LGPL-3.0-or-later
// The polynomial value sieve (sieve/poly_sieve.hpp; docs/design/sieve.md section 5).
#include "nt/poly_sieve.hpp"
#include "common/query_count.hpp"
#include "common/check.hpp"
#include "nt/buckets.hpp"
#include "nt/prime_sieve.hpp"
#include "nt/word.hpp"
#include "common/algo.hpp"
#include <new>

namespace sbn4::nt {
namespace {

using i128 = __int128;

constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }
constexpr uint64_t ceil_div(uint64_t a, uint64_t b) noexcept { return a / b + (a % b != 0); }
uint64_t pow2_at_least(uint64_t n) noexcept { uint64_t p = 1; while (p < n) p <<= 1; return p; }
uint64_t pow2_at_most(uint64_t n) noexcept { uint64_t p = 1; while (2 * p <= n) p <<= 1; return p; }

// The table: a head, then per prime its inverse, the prime and how many roots (16 bytes), then per prime
// roots_per_prime slots of (root, form).
struct table_head {
    uint64_t identity;   // the plan's (checked at cursor open)
    uint64_t primes;     // in the table
    uint64_t small;      // of them up to small_max
    uint64_t reserved[5];
};
struct prime_info {
    uint64_t inv;   // 2-adic inverse (0 for 2)
    uint32_t p;
    uint32_t nroots;
};
struct root_slot {
    uint32_t r;
    uint32_t form;
};
static_assert(sizeof(table_head) == 64 && sizeof(prime_info) == 16 && sizeof(root_slot) == 8);

uint64_t info_offset() noexcept { return sizeof(table_head); }
uint64_t roots_offset(const poly_sieve_plan &p) noexcept { return info_offset() + align64(p.table_primes * 16); }

// The plan's identity: a hash of the forms, the range and the bounds.
uint64_t identity(const poly_sieve_plan &p) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 0xbf58476d1ce4e5b9ull; h ^= h >> 31; };
    for (unsigned i = 0; i < p.count; ++i) {
        for (int64_t c : p.forms[i].c) mix(uint64_t(c));
        mix(p.forms[i].degree), mix(p.form_bound[i]);
    }
    mix(p.k0), mix(p.k1), mix(p.prime_bound), mix(p.small_max);
    return h;
}

// f(k) exactly (|f| < 2^64 on the range by the magnitude check, so Horner stays within 2^64 in magnitude)
i128 eval(const poly_form &f, uint64_t k) noexcept {
    i128 v = 0;
    for (int i = int(f.degree); i >= 0; --i) v = v * i128(k) + f.c[i];
    return v;
}
// f(k) mod 2^64
uint64_t eval_wrap(const poly_form &f, uint64_t k) noexcept {
    uint64_t v = 0;
    for (int i = int(f.degree); i >= 0; --i) v = v * k + uint64_t(f.c[i]);
    return v;
}
constexpr uint64_t gcd64(uint64_t a, uint64_t b) noexcept {
    while (b) { const uint64_t t = a % b; a = b, b = t; }
    return a;
}
// sum |c_i| K^i < 2^64
bool magnitude_ok(const poly_form &f, uint64_t K) noexcept {
    u128 sum = 0;
    for (unsigned i = 0; i <= f.degree; ++i) {
        u128 t = f.c[i] < 0 ? u128(uint64_t(-(f.c[i] + 1)) + 1) : u128(uint64_t(f.c[i]));
        for (unsigned j = 0; j < i && t; ++j) {
            if (t > (u128(1) << 64) / (u128(K) + 1)) return false;
            t *= K;
        }
        sum += t;
        if (sum >> 64) return false;
    }
    return true;
}
// f monotone on [a, b]: the Taylor coefficients at a (in k - a) beyond the constant all >= 0, or those at b (in b - k)
// all >= 0. binom(i, j) a^(i-j) c_i stays below 6 2^64 by the magnitude check.
bool monotone(const poly_form &f, uint64_t a, uint64_t b) noexcept {
    const unsigned d = f.degree;
    static constexpr int64_t binom[5][5] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}};
    auto taylor_nonneg = [&](uint64_t x, bool mirrored) {
        for (unsigned j = 1; j <= d; ++j) {
            i128 s = 0;
            for (unsigned i = j; i <= d; ++i) {
                i128 t = i128(f.c[i]) * binom[i][j];
                for (unsigned e = 0; e < i - j; ++e) t *= i128(x);
                s += t;
            }
            if (mirrored && (j & 1)) s = -s;   // f(x - t): (-1)^j
            if (s < 0) return false;
        }
        return true;
    };
    return taylor_nonneg(a, false) || taylor_nonneg(b, true);
}

constexpr uint16_t first_primes[15] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
// distinct primes up to bound that a value up to largest can hold: the product of the smallest ones
unsigned omega_cap(uint64_t largest, uint64_t bound) noexcept {
    u128 prod = 1;
    unsigned m = 0;
    for (uint16_t q : first_primes) {
        if (q > bound || prod * q > largest) break;
        prod *= q, ++m;
    }
    return m;
}

struct poly_entry {   // a big prime's root: its next hit
    uint32_t idx;   // the prime's table index
    uint32_t of;    // the term's offset within its chunk << 4 | form
};
using poly_ring = detail::bucket_ring<poly_entry, 8192>;

// prepare: the primes of [2, end) by windows [k W, (k + 1) W) (the first from 2, the last to end), whole windows per
// rank. A short window has a short segment, possibly with big primes and their bucket blocks, so its frame can exceed
// a whole one's: the quote takes the larger of the last two windows' (whole windows' frames grow with their end).
constexpr uint64_t prepare_window = uint64_t(1) << 20;
uint64_t window_lo(uint64_t k) noexcept { return sbn4::algo::max<uint64_t>(2, k * prepare_window); }
uint64_t window_hi(uint64_t k, uint64_t end) noexcept { return sbn4::algo::min(end, (k + 1) * prepare_window); }
uint64_t window_frame(uint64_t a, uint64_t b) noexcept {
    prime_sieve_plan ps{};
    prime_sieve_query(a, b, prime_limits{}, ps);
    return ps.frame_bytes;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- query

status poly_sieve_query(const poly_sieve_spec &s, const poly_sieve_limits &lim, poly_sieve_plan &p) noexcept {
    SBN4_COUNT_QUERY(poly_sieve);
    std::memset(&p, 0, sizeof p);
    auto limit = [](uint32_t id) {
        status st;
        st.c = code::unsupported, st.about = subject::size_limit, st.value = id;
        return st;
    };
    if (s.count < 1 || s.count > poly_max_forms || !s.forms || s.k0 >= s.k1) return limit(poly_limit_forms);
    p.count = s.count, p.k0 = s.k0, p.k1 = s.k1, p.bound = s.bound;
    const uint64_t K = s.k1 - 1;
    for (unsigned i = 0; i < s.count; ++i) {
        const poly_form &f = s.forms[i];
        if (f.degree < 1 || f.degree > poly_max_degree || f.c[f.degree] == 0) return limit(poly_limit_forms);
        poly_form &g = p.forms[i];
        g.degree = f.degree;
        uint64_t content = 0;
        for (unsigned j = 0; j <= f.degree; ++j) {
            g.c[j] = f.c[j];
            content = gcd64(content, f.c[j] < 0 ? uint64_t(-(f.c[j] + 1)) + 1 : uint64_t(f.c[j]));
        }
        if (content != 1) return limit(poly_limit_content);
        if (!magnitude_ok(g, K)) return limit(poly_limit_magnitude);
        if (!monotone(g, s.k0, K)) return limit(poly_limit_monotone);
        const i128 a = eval(g, s.k0), b = eval(g, K);
        if (sbn4::algo::min(a, b) < 1) return limit(poly_limit_positive);
        p.largest[i] = uint64_t(sbn4::algo::max(a, b));
        const uint64_t full = isqrt(p.largest[i]);
        p.form_bound[i] = s.bound ? sbn4::algo::min(s.bound, full) : full;
        p.prime_bound = sbn4::algo::max(p.prime_bound, p.form_bound[i]);
        p.roots_per_prime += f.degree;
        p.cap = sbn4::algo::max(p.cap, omega_cap(p.largest[i], p.form_bound[i]));
    }
    p.cap = sbn4::algo::max(p.cap, 1u);
    p.record_bytes = uint32_t((((9 + p.cap + 3) & ~3u) + 4 * p.cap + 7) & ~7u);
    p.table_primes = p.prime_bound >= 2 ? prime_count_upper(p.prime_bound) : 0;
    // a chunk's records within 256 KiB (L2)
    const uint64_t term_bytes = uint64_t(p.count) * p.record_bytes;
    p.chunk_terms = sbn4::algo::min(pow2_at_most(sbn4::algo::clamp<uint64_t>((256 << 10) / term_bytes, 64, 1 << 16)),
                             pow2_at_least(s.k1 - s.k0));
    p.log2_chunk = uint32_t(__builtin_ctzll(p.chunk_terms));
    // 2 always crosses chunks in the loop (its hits strip a power of two: the buckets' hits divide by an odd prime's
    // inverse; a range of one term has chunks of one)
    p.small_max = sbn4::algo::min(p.prime_bound, sbn4::algo::max<uint64_t>(p.chunk_terms, 2));
    const uint64_t small_room = p.prime_bound >= 2 ? prime_count_upper(p.small_max) : 0;
    if (p.prime_bound > p.small_max) {
        p.ring_slots = pow2_at_least(p.prime_bound / p.chunk_terms + 2);
        p.pool_blocks = ceil_div(p.table_primes * p.roots_per_prime, poly_ring::block_entries) + p.ring_slots + 2;
    }
    p.table_bytes = info_offset() + align64(p.table_primes * 16) + align64(p.table_primes * p.roots_per_prime * 8);
    p.cursor_bytes = 2 * 4096 /* the cursor */ + align64(p.chunk_terms * term_bytes) +
                     align64(small_room * p.roots_per_prime * 4) +
                     (p.ring_slots ? poly_ring::frame_bytes(p.ring_slots, p.pool_blocks) : 0) + 4 * 64;
    // ranks: a part holds a few chunks and outweighs its start (a residue per big root)
    p.rank_terms = sbn4::algo::max<uint64_t>(4 * p.chunk_terms, 2 * p.table_primes * p.roots_per_prime);
    const uint64_t span = s.k1 - s.k0;
    unsigned w = sbn4::algo::max(1u, sbn4::algo::min(lim.threads, 64u));
    if (span / p.rank_terms < w) w = unsigned(sbn4::algo::max<uint64_t>(1, span / p.rank_terms));
    // prepare: per rank a prime sieve frame for a window and the window's primes
    uint64_t prepare_rank = 0;
    if (p.prime_bound >= 2) {
        const uint64_t end = p.prime_bound + 1, nw = ceil_div(end, prepare_window);
        uint64_t fb = window_frame(window_lo(nw - 1), window_hi(nw - 1, end));
        if (nw >= 2) fb = sbn4::algo::max(fb, window_frame(window_lo(nw - 2), window_hi(nw - 2, end)));
        prepare_rank = align64(fb) + align64((prime_count_upper(prepare_window) + 64) * 8) + 128;
    }
    // The budget ladder (contract 05): the width above, then fewer ranks, the widest whose need fits; the need of a
    // width: the table and the larger of prepare's and the run's frames (prepare runs first, the table then held)
    const uint64_t per_rank = sbn4::algo::max(align64(p.cursor_bytes), prepare_rank);
    const uint64_t one = p.table_bytes + per_rank + 64;
    if (lim.memory_bytes && p.table_bytes + w * per_rank + 64 > lim.memory_bytes) {
        if (one > lim.memory_bytes) {
            status st;
            st.c = code::insufficient, st.about = subject::memory_bytes;
            st.needed = one, st.limit = lim.memory_bytes;
            return st;
        }
        w = unsigned(sbn4::algo::min<uint64_t>(w - 1, (lim.memory_bytes - p.table_bytes - 64) / per_rank));
    }
    p.width = w;
    p.frame_bytes = w * align64(p.cursor_bytes) + 64;
    if (prepare_rank) p.prepare_bytes = w * prepare_rank + 64;
    return ok_status();
}

// --------------------------------------------------------------------------------------------------------- prepare

namespace {

struct prepare_job {
    const poly_sieve_plan *plan;
    uint8_t *table;
    uint8_t *frames;   // rank r's part at frames + r * part
    uint64_t part;
    unsigned width;
    uint64_t end;         // the numbers [2, end)
    uint64_t lo[65];      // rank r: the windows [lo[r], lo[r + 1])
    uint64_t count[64];   // its primes
    uint64_t first[64];   // its first table index
};

// The primes of [a, b) into buf (a window), count returned
uint64_t window_primes(uint64_t a, uint64_t b, uint8_t *mem, uint64_t mem_bytes, uint64_t *buf, uint64_t cap) noexcept {
    prime_sieve_plan ps{};
    prime_sieve_query(a, b, prime_limits{}, ps);
    SBN4_INVARIANT(ps.frame_bytes <= mem_bytes, "poly sieve: the prepare window within its quoted frame");
    frame f(mem, ps.frame_bytes);
    return prime_sieve_generate(ps, exec{f}, buf, cap);
}

void prepare_rank(void *ctx, unsigned r, unsigned pass) noexcept;
void prepare_count(void *ctx, unsigned r, unsigned) { prepare_rank(ctx, r, 0); }
void prepare_fill(void *ctx, unsigned r, unsigned) { prepare_rank(ctx, r, 1); }

void prepare_rank(void *ctx, unsigned r, unsigned pass) noexcept {
    auto &j = *static_cast<prepare_job *>(ctx);
    const poly_sieve_plan &p = *j.plan;
    uint8_t *mem = j.frames + r * j.part;
    const uint64_t buf_cap = prime_count_upper(prepare_window) + 64;
    uint64_t *buf = reinterpret_cast<uint64_t *>(mem);
    uint8_t *sieve_mem = mem + align64(buf_cap * 8);
    const uint64_t sieve_bytes = j.part - align64(buf_cap * 8) - 64;
    auto *info = reinterpret_cast<prime_info *>(j.table + info_offset());
    auto *roots = reinterpret_cast<root_slot *>(j.table + roots_offset(p));
    const unsigned R = p.roots_per_prime;
    uint64_t idx = pass ? j.first[r] : 0, total = 0;
    for (uint64_t k = j.lo[r]; k < j.lo[r + 1]; ++k) {
        const uint64_t n = window_primes(window_lo(k), window_hi(k, j.end), sieve_mem, sieve_bytes, buf, buf_cap);
        total += n;
        if (!pass) continue;
        for (uint64_t t = 0; t < n; ++t, ++idx) {
            const uint64_t q = buf[t];
            prime_info &in = info[idx];
            in.p = uint32_t(q), in.inv = q == 2 ? 0 : binvert(q);
            root_slot *rs = roots + idx * R;
            unsigned m = 0;
            for (unsigned i = 0; i < p.count; ++i) {
                if (q > p.form_bound[i]) continue;
                uint32_t rr[poly_max_degree];
                const unsigned c = poly_roots_mod(p.forms[i].c, p.forms[i].degree, q, rr);
                for (unsigned s = 0; s < c; ++s) rs[m++] = {rr[s], i};
            }
            in.nroots = m;
            for (unsigned s = m; s < R; ++s) rs[s] = {0, 0};
        }
    }
    if (!pass) j.count[r] = total;
}

}  // namespace

poly_roots poly_sieve_prepare(const poly_sieve_plan &p, const exec &e, void *storage) noexcept {
    auto *t = static_cast<uint8_t *>(storage);
    std::memset(t, 0, info_offset());
    auto &h = *reinterpret_cast<table_head *>(t);
    h.identity = identity(p);
    if (p.prime_bound < 2) return {storage};
    frame_scope scope(e.stack);
    const unsigned width = sbn4::algo::max(1u, sbn4::algo::min<unsigned>(p.width, e.team.t ? e.team.width : 1));
    prepare_job j{};
    j.plan = &p, j.table = t, j.width = width;
    j.part = (p.prepare_bytes - 64) / p.width;
    j.part &= ~uint64_t(63);
    j.frames = static_cast<uint8_t *>(e.stack.take(j.part * width, 64));
    j.end = p.prime_bound + 1;
    const uint64_t nw = ceil_div(j.end, prepare_window);
    for (unsigned r = 0; r <= width; ++r) j.lo[r] = nw * r / width;
    if (width == 1) {
        prepare_rank(&j, 0, 0);
    } else
        team_run(team_part(e.team, 0, width), prepare_count, &j);
    uint64_t at = 0;
    for (unsigned r = 0; r < width; ++r) j.first[r] = at, at += j.count[r];
    SBN4_INVARIANT(at <= p.table_primes, "poly sieve: the primes within the table's room");
    if (width == 1) {
        prepare_rank(&j, 0, 1);
    } else
        team_run(team_part(e.team, 0, width), prepare_fill, &j);
    h.primes = at;
    const auto *info = reinterpret_cast<const prime_info *>(t + info_offset());
    uint64_t small = 0;
    while (small < at && info[small].p <= p.small_max) ++small;
    h.small = small;
    return {storage};
}

// ---------------------------------------------------------------------------------------------------------- cursor

struct poly_cursor {
    const prime_info *info;
    const root_slot *roots;
    uint64_t small;           // the table's primes up to small_max (the first ones)
    uint64_t pos, to;         // the next term, the end
    uint64_t chunk;           // terms per chunk
    uint32_t count, R, cap, rb, log2_chunk;
    bool has_big;
    uint8_t *records;
    uint32_t *next;           // per small prime and root slot: the next hit's offset in the next chunk
    poly_ring ring;
    poly_form forms[poly_max_forms];
};
static_assert(sizeof(poly_cursor) <= 2 * 4096);

namespace {

// l | f(k) at the record: divide its cofactor by l as often as it goes, append (l, e)
[[gnu::always_inline]] inline void hit(uint8_t *rec, uint32_t l, uint64_t inv, unsigned prime_at) noexcept {
    uint64_t x;
    std::memcpy(&x, rec, 8);
    uint64_t q = x * inv, t;
    unsigned e = 1;
    while (divides(q, l, inv, t)) q = t, ++e;
    std::memcpy(rec, &q, 8);
    const unsigned c = rec[8];
    rec[9 + c] = uint8_t(e);
    std::memcpy(rec + prime_at + 4 * c, &l, 4);
    rec[8] = uint8_t(c + 1);
}
[[gnu::always_inline]] inline void hit2(uint8_t *rec, unsigned prime_at) noexcept {
    uint64_t x;
    std::memcpy(&x, rec, 8);
    const unsigned e = unsigned(__builtin_ctzll(x));
    x >>= e;
    std::memcpy(rec, &x, 8);
    const unsigned c = rec[8];
    rec[9 + c] = uint8_t(e);
    const uint32_t two = 2;
    std::memcpy(rec + prime_at + 4 * c, &two, 4);
    rec[8] = uint8_t(c + 1);
}

}  // namespace

poly_cursor *poly_cursor_open(const poly_sieve_plan &p, poly_roots roots, uint64_t from, uint64_t to,
                              void *storage) noexcept {
    const auto *t = static_cast<const uint8_t *>(roots.table);
    const auto &h = *reinterpret_cast<const table_head *>(t);
    SBN4_CHECKED_INVARIANT(h.identity == identity(p), "poly sieve: the root table is the plan's");
    SBN4_REQUIRE(p.k0 <= from && from <= to && to <= p.k1, "poly sieve: the cursor's range within the plan's");
    frame f(storage, p.cursor_bytes);
    auto *c = static_cast<poly_cursor *>(f.take(2 * 4096, 64));
    new (c) poly_cursor{};
    c->info = reinterpret_cast<const prime_info *>(t + info_offset());
    c->roots = reinterpret_cast<const root_slot *>(t + roots_offset(p));
    c->small = h.primes ? h.small : 0;
    c->pos = from, c->to = to, c->chunk = p.chunk_terms;
    c->count = p.count, c->R = p.roots_per_prime, c->cap = p.cap, c->rb = p.record_bytes, c->log2_chunk = p.log2_chunk;
    std::memcpy(c->forms, p.forms, sizeof c->forms);
    c->records = static_cast<uint8_t *>(f.take(align64(p.chunk_terms * p.count * p.record_bytes), 64));
    const uint64_t small_room = p.prime_bound >= 2 ? prime_count_upper(p.small_max) : 0;
    c->next = static_cast<uint32_t *>(f.take(align64(small_room * p.roots_per_prime * 4), 64));
    const unsigned R = c->R;
    for (uint64_t idx = 0; idx < c->small; ++idx) {
        const uint32_t l = c->info[idx].p;
        const uint64_t at = from % l;
        for (unsigned s = 0; s < c->info[idx].nroots; ++s) {
            const uint32_t r = c->roots[idx * R + s].r;
            c->next[idx * R + s] = uint32_t(r >= at ? r - at : r + l - at);
        }
    }
    c->has_big = p.ring_slots && h.primes > c->small && from < to;
    if (c->has_big) {
        c->ring.init(f, p.ring_slots, p.pool_blocks, (to - from - 1) >> p.log2_chunk);
        const uint64_t span = to - from, mask = p.chunk_terms - 1;
        for (uint64_t idx = c->small; idx < h.primes; ++idx) {
            const uint32_t l = c->info[idx].p;
            const uint64_t at = from % l;
            for (unsigned s = 0; s < c->info[idx].nroots; ++s) {
                const root_slot rs = c->roots[idx * R + s];
                const uint64_t j = rs.r >= at ? rs.r - at : rs.r + l - at;   // the first hit's offset from `from`
                c->ring.push_at(c->ring.slot_or_sink(j < span ? j >> p.log2_chunk : c->ring.last + 1),
                                {uint32_t(idx), uint32_t((j & mask) << 4 | rs.form)});
            }
        }
    }
    return c;
}

bool poly_cursor_next(poly_cursor *c, poly_chunk &out) noexcept {
    if (c->pos >= c->to) return false;
    const uint32_t n = uint32_t(sbn4::algo::min(c->chunk, c->to - c->pos));
    const uint32_t count = c->count, rb = c->rb, R = c->R;
    const uint64_t term = uint64_t(count) * rb;
    const unsigned prime_at = (9 + c->cap + 3) & ~3u;
    // the values: f(pos + j) by forward differences mod 2^64 (exact: every value lies in [1, 2^64))
    for (uint32_t i = 0; i < count; ++i) {
        const poly_form &f = c->forms[i];
        uint8_t *rec = c->records + uint64_t(i) * rb;
        if (f.degree == 1) {
            uint64_t v = eval_wrap(f, c->pos);
            const uint64_t a = uint64_t(f.c[1]);
            for (uint32_t j = 0; j < n; ++j, rec += term, v += a) std::memcpy(rec, &v, 8), rec[8] = 0;
            continue;
        }
        uint64_t d[poly_max_degree + 1];
        for (unsigned m = 0; m <= f.degree; ++m) d[m] = eval_wrap(f, c->pos + m);
        for (unsigned m = 1; m <= f.degree; ++m)
            for (unsigned q = f.degree; q >= m; --q) d[q] -= d[q - 1];
        for (uint32_t j = 0; j < n; ++j, rec += term) {
            std::memcpy(rec, &d[0], 8), rec[8] = 0;
            for (unsigned m = 0; m < f.degree; ++m) d[m] += d[m + 1];
        }
    }
    // small primes: each root's hits in the chunk
    for (uint64_t idx = 0; idx < c->small; ++idx) {
        const prime_info in = c->info[idx];
        const uint32_t l = in.p;
        uint32_t *nx = c->next + idx * R;
        const root_slot *rs = c->roots + idx * R;
        for (unsigned s = 0; s < in.nroots; ++s) {
            uint8_t *base = c->records + uint64_t(rs[s].form) * rb;
            uint64_t j = nx[s];
            if (l == 2)
                for (; j < n; j += 2) hit2(base + j * term, prime_at);
            else
                for (; j < n; j += l) hit(base + j * term, l, in.inv, prime_at);
            nx[s] = uint32_t(j - n);
        }
    }
    // big primes: this chunk's bucket
    if (c->has_big) {
        const uint64_t mask = c->chunk - 1;
        const unsigned lg = c->log2_chunk;
        // (in the last chunk a hit can lie past the range's end, j >= n: a term the chunk holds no record of)
        c->ring.drain([&](const poly_entry &e) {
            const prime_info in = c->info[e.idx];
            const uint64_t j = e.of >> 4;
            const unsigned form = e.of & 15;
            if (__builtin_expect(j < n, 1)) hit(c->records + j * term + uint64_t(form) * rb, in.p, in.inv, prime_at);
            const uint64_t nj = j + in.p;
            c->ring.push_at(c->ring.slot_or_sink(c->ring.base + (nj >> lg)), {e.idx, uint32_t((nj & mask) << 4 | form)});
        });
        c->ring.advance();
    }
    out.k = c->pos, out.terms = n, out.forms = count, out.record_bytes = rb, out.cap = c->cap, out.records = c->records;
    c->pos += n;
    return true;
}

// ------------------------------------------------------------------------------------------------------------ run

namespace {

struct run_job {
    const poly_sieve_plan *plan;
    poly_roots roots;
    uint8_t *frames;
    poly_chunk_fn fn;
    void *ctx;
    uint64_t lo[65];
};

void run_rank(void *ctx, unsigned r, unsigned) {
    auto &j = *static_cast<run_job *>(ctx);
    poly_cursor *c = poly_cursor_open(*j.plan, j.roots, j.lo[r], j.lo[r + 1], j.frames + r * align64(j.plan->cursor_bytes));
    poly_chunk ch;
    while (poly_cursor_next(c, ch)) j.fn(j.ctx, r, ch);
}

}  // namespace

void poly_sieve_run(const poly_sieve_plan &p, poly_roots roots, const exec &e, poly_chunk_fn fn, void *ctx) noexcept {
    frame_scope scope(e.stack);
    const unsigned width = sbn4::algo::max(1u, sbn4::algo::min<unsigned>(p.width, e.team.t ? e.team.width : 1));
    run_job j{&p, roots, static_cast<uint8_t *>(e.stack.take(width * align64(p.cursor_bytes), 64)), fn, ctx, {}};
    // parts on chunk boundaries from k0
    const uint64_t chunks = ceil_div(p.k1 - p.k0, p.chunk_terms);
    for (unsigned r = 0; r <= width; ++r)
        j.lo[r] = r == width ? p.k1 : sbn4::algo::min(p.k1, p.k0 + uint64_t(u128(chunks) * r / width) * p.chunk_terms);
    if (width == 1) run_rank(&j, 0, 0);
    else team_run(team_part(e.team, 0, width), run_rank, &j);
}

}  // namespace sbn4::nt
