// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of special/gamma.cpp's translation unit, included there at its place inside the file's anonymous namespace (not
// a header of its own: it uses what the file and the parts before it define). m! by prime swing (fact_shape, fact_run;
// docs/proofs/gamma-fn.md 15.2), for the context's build and the integer points. Before it: special/gamma_context.inc;
// after it: special/gamma_stirling.inc.

// ---------------------------------------------------------------------------------------------------------------
// m! by prime swing (docs/proofs/gamma-fn.md 15.2; the idea of GMP's mpz_oddfac_1): m! = odd(m!) 2^(m - popcount m),
// odd(m!) = odd(floor(m/2)!)^2 odd(swing(m)), swing(m) = m! / floor(m/2)!^2 = prod_(p <= m) p^e_p with e_p = sum_i
// (floor(m / p^i) mod 2): the primes of (m/2, m], (m/4, m/3], ... (floor(m/p) odd) once, those up to sqrt(m) to the power
// e_p (p^e_p <= m); odd(m!) for m <= 25 from a table. A swing's factors go into words, words into leaves of at least
// fact_leaf limbs (single-limb products), leaves into a binary counter (level i: the product of 2^i leaves), so every
// product has a shape known before the run: each operand zero-padded to its bound, the quote exact (mul_need_of at those
// shapes). A value longer than K limbs keeps its top K (ex: the limbs dropped; a square doubles it). The odd primes below
// 2^16 come from a 4 KiB table, above from the prime sieve (nt/prime_sieve.hpp) into a bitmap of the odd numbers.

inline constexpr unsigned fact_table_max = 25;
constexpr std::array<limb, fact_table_max + 1> oddfac_table = [] {
    std::array<limb, fact_table_max + 1> t{};
    limb v = 1;
    t[0] = 1;
    for (unsigned k = 1; k <= fact_table_max; ++k) t[k] = v *= limb(k >> std::countr_zero(k));
    return t;
}();
inline constexpr uint64_t fact_table_primes = uint64_t(1) << 16;
constexpr std::array<uint64_t, fact_table_primes / 128> odd_prime_bits = [] {   // bit i: 2 i + 1 is prime
    std::array<uint64_t, fact_table_primes / 128> b{};
    for (auto &w : b) w = ~uint64_t(0);
    b[0] &= ~uint64_t(1);   // (1)
    for (uint64_t i = 1; (2 * i + 1) * (2 * i + 1) < fact_table_primes; ++i)
        if ((b[i >> 6] >> (i & 63)) & 1)
            for (uint64_t j = ((2 * i + 1) * (2 * i + 1)) / 2; j < fact_table_primes / 2; j += 2 * i + 1) b[j >> 6] &= ~(uint64_t(1) << (j & 63));
    return b;
}();
inline constexpr size_t fact_leaf = 8;          // a leaf's limbs at least (single-limb products below)
// up to this N the odd parts of 1 .. N go into words, the words into the product by single-limb steps (no swing: its
// ranges and the small primes' exponents cost more there; measured, bench/runs/2026-11-10_exact fs.cpp); probes set it
#ifndef SBN4_FACT_DIRECT
inline constexpr uint64_t fact_direct_max = 380;
#else
inline constexpr uint64_t fact_direct_max = SBN4_FACT_DIRECT;
#endif
inline constexpr unsigned fact_levels = 48;
inline constexpr size_t fact_stack_limbs = 2048;   // the stack mode: every buffer within this many limbs, no frame

struct fshape {
    uint64_t N = 0;
    size_t K = SIZE_MAX;
    unsigned J = 0;                            // the levels m_j = N >> j, j = 0 .. J (m_J <= 25)
    unsigned A = 0;                            // the counter's levels (the largest swing's)
    size_t LR[fact_levels], LS[fact_levels];   // odd(m_j!), odd(swing(m_j)) at most (limbs, after the cut)
    size_t cap[fact_levels];                   // the counter's level i at most (after the cut)
    size_t room_r, room_s, room_t, leaf_room;  // R's two buffers, S's, the counter's two temporaries, the leaf's
    uint64_t bitmap_words = 0;                 // 0: the table
    uint64_t chunk = 0, pcap = 0;              // the sieve's chunk (numbers) and its primes' buffer
    size_t total = 0;                          // every buffer's limbs (aligned), the result's first
    size_t out_room = 0;                       // the result's
    uint64_t need = 0;                         // the products' and the sieve's frames at most
    bool stack = false;                        // all on the machine stack, no frame
    bool direct = false;                       // N <= fact_direct_max: single-limb steps
};
uint64_t isqrt_u64(uint64_t m) noexcept {   // floor(sqrt(m)), m < 2^52 here
    uint64_t q = uint64_t(std::sqrt(double(m)));
    while (q * q > m) --q;
    while ((q + 1) * (q + 1) <= m) ++q;
    return q;
}
constexpr size_t al8(size_t n) noexcept { return (n + slack + 7) & ~size_t(7); }   // (a buffer's limbs, 64-byte steps)
// the primes of (x, x + y] through the sieve: 2y / ln y bounds their count (Montgomery and Vaughan 1973, x >= 1, y > 1)
uint64_t fact_chunk(uint64_t pcap) noexcept { return uint64_t(double(pcap) * (std::log(double(pcap)) - 1) / 2); }

// pw: the relative bits N! needs, 0: exact; frame_only: no stack mode (a caller that quotes on its frame)
void fact_shape(fshape &s, uint64_t N, int64_t pw, bool frame_only = false) noexcept {
    s.N = N;
    if (N <= fact_direct_max) {   // odd(N!) < 2^(N bit_width(N)), the shift's limb
        s.direct = true, s.stack = !frame_only;
        s.out_room = size_t(N * uint64_t(std::bit_width(N | 1)) / 64) + 3;
        s.total = al8(s.out_room);
        return;
    }
    s.K = pw > 0 ? sbn4::algo::max<size_t>(size_t((double(pw) + 8 + std::log2(double(N) + 1)) / 64) + 3, 12) : SIZE_MAX;
    unsigned J = 0;
    while ((N >> J) > fact_table_max) ++J;
    s.J = J;
    const plan::mul_rule r = tree_rule();
    uint64_t need = 0;
    s.LR[J] = 1;
    size_t room_r = 2;
    for (unsigned j = J; j-- > 0;) {   // swing(m) <= m 2^(m - 1): m + log2 m bits
        const uint64_t m = N >> j;
        s.LS[j] = sbn4::algo::min(size_t((double(m) + std::log2(double(m)) + 2) / 64) + 2, s.K);
        const size_t a = sbn4::algo::min(2 * s.LR[j + 1], s.K);
        s.LR[j] = sbn4::algo::min(a + s.LS[j], s.K);
        room_r = sbn4::algo::max({room_r, 2 * s.LR[j + 1] + 1, a + s.LS[j] + 1});
        need = sbn4::algo::max({need, plan::mul_need_of(s.LR[j + 1], s.LR[j + 1], true, r).frame,
                         plan::mul_need_of(sbn4::algo::max(a, s.LS[j]), sbn4::algo::min(a, s.LS[j]), false, r).frame});
    }
    s.room_r = room_r + 1;   // (the final shift's spare limb)
    // the counter: leaves of fact_leaf .. fact_leaf + 1 limbs, at most (bits(swing) / (64 (fact_leaf - 1)) + 1) of them
    const uint64_t nl = (N + 48) / (64 * (fact_leaf - 1)) + 1;
    s.A = unsigned(std::bit_width(nl));
    for (unsigned i = 0; i <= s.A; ++i) {
        s.cap[i] = sbn4::algo::min(sbn4::algo::min<size_t>(size_t(1) << sbn4::algo::min(i, 40u), size_t(1) << 40) * (fact_leaf + 1), s.K);
        if (i < s.A) need = sbn4::algo::max(need, plan::mul_need_of(s.cap[i], s.cap[i], false, r).frame);
    }
    s.room_t = 2 * s.cap[s.A] + 2;
    s.room_s = (J ? s.LS[0] : 1) + 1;
    s.leaf_room = sbn4::algo::max(fact_leaf + 2, s.cap[0]) + 1;
    // the primes: the table, else the sieve's chunks into a bitmap
    if (N >= fact_table_primes) {
        s.bitmap_words = N / 128 + 1;
        s.pcap = N < (uint64_t(1) << 26) ? uint64_t(1) << 14 : uint64_t(1) << 16;
        s.chunk = fact_chunk(s.pcap);
        nt::prime_limits pl;
        for (uint64_t x = 0; x < N; x += s.chunk) {
            nt::prime_sieve_plan pp;
            if (nt::prime_sieve_query(x + 1, sbn4::algo::min(x + s.chunk, N) + 1, pl, pp).ok()) need = sbn4::algo::max(need, pp.frame_bytes);
        }
    }
    s.out_room = s.room_r;
    size_t t = al8(s.out_room) + 2 * al8(s.room_r) + al8(s.room_s) + 2 * al8(s.room_t) + al8(s.leaf_room);
    for (unsigned i = 0; i < s.A; ++i) t += al8(s.cap[i] + 1);
    if (s.bitmap_words) t += al8(s.bitmap_words) + al8(s.pcap);
    s.total = t;
    s.need = need;
    s.stack = !frame_only && !need && !s.bitmap_words && t <= fact_stack_limbs;
}
// a value's top K limbs (ex: the limbs dropped)
void fact_cut(limb *x, size_t &n, int64_t &ex, size_t K) noexcept {
    if (n <= K) return;
    std::memmove(x, x + (n - K), K * 8);
    ex += int64_t(n - K), n = K;
}
void fact_pad(limb *x, size_t n, size_t to) noexcept {
    if (to > n) std::memset(x + n, 0, (to - n) * 8);
}
// the odd primes p in (lo, hi] of a bitmap of the odd numbers (bit i: 2 i + 1)
template <class F> void fact_primes(const uint64_t *bits, uint64_t lo, uint64_t hi, F &&f) noexcept {
    if (hi < 3 || hi <= lo) return;
    const uint64_t ia = sbn4::algo::max<uint64_t>(lo + 1, 3) / 2, ib = (hi - 1) / 2;
    if (ia > ib) return;
    for (uint64_t w = ia >> 6; w <= ib >> 6; ++w) {
        uint64_t v = bits[w];
        if (w == ia >> 6) v &= ~uint64_t(0) << (ia & 63);
        if (w == ib >> 6 && (ib & 63) != 63) v &= (uint64_t(2) << (ib & 63)) - 1;
        for (; v; v &= v - 1) f(2 * (64 * w + uint64_t(std::countr_zero(v))) + 1);
    }
}

struct fact_counter {
    const fshape &s;
    const exec e;
    plan::mul_rule r;
    limb *B[fact_levels];
    size_t n[fact_levels];
    int64_t ex[fact_levels];
    bool full[fact_levels];
    limb *T[2];
    limb *L;   // the leaf
    size_t ln = 1;
    limb W = 1;   // the word
    bool any = false;
    void push(limb *x, size_t xn, int64_t xe) noexcept {   // a leaf (or a partial) at level 0
        unsigned i = 0, t = 0;
        for (; full[i]; ++i, t ^= 1) {   // B[i] x at the shape (cap i, cap i) into a temporary
            fact_pad(B[i], n[i], s.cap[i]), fact_pad(x, xn, s.cap[i]);
            plan::mul_by_rule(e, T[t], B[i], s.cap[i], x, s.cap[i], false, r);
            xn = trim(T[t], 2 * s.cap[i]), xe += ex[i], x = T[t], full[i] = false;
            fact_cut(x, xn, xe, s.K);
        }
        std::memcpy(B[i], x, xn * 8);
        n[i] = xn, ex[i] = xe, full[i] = true, any = true;
    }
    void word(limb w) noexcept {
        if (const limb c = core::mul_1(L, L, ln, w)) L[ln++] = c;
        if (ln >= fact_leaf) push(L, ln, 0), L[0] = 1, ln = 1;
    }
    void factor(limb f) noexcept {
        limb t;
        if (__builtin_mul_overflow(W, f, &t)) word(W), W = f;
        else W = t;
    }
    // the product of everything into S (room s.room_s): its length, *se its exponent
    size_t finish(limb *S, int64_t &se) noexcept {
        if (W > 1) word(W);
        if (ln > 1 || L[0] > 1) push(L, ln, 0);
        W = 1, L[0] = 1, ln = 1;
        se = 0;
        if (!any) return S[0] = 1, size_t(1);
        limb *acc = nullptr;   // (in a temporary: padded to the next level's shape, past its own level's room)
        size_t an = 0;
        unsigned t = 0;
        for (unsigned i = 0; i <= s.A; ++i) {
            if (!full[i]) continue;
            full[i] = false;
            if (!acc) {
                acc = T[t], an = n[i], se = ex[i], t ^= 1;
                std::memcpy(acc, B[i], an * 8);
                continue;
            }
            fact_pad(B[i], n[i], s.cap[i]), fact_pad(acc, an, s.cap[i]);
            plan::mul_by_rule(e, T[t], B[i], s.cap[i], acc, s.cap[i], false, r);
            an = trim(T[t], 2 * s.cap[i]), se += ex[i], acc = T[t], t ^= 1;
            fact_cut(acc, an, se, s.K);
        }
        any = false;
        std::memcpy(S, acc, an * 8);
        return an;
    }
};

// N! on the buffer buf (s.total limbs; its first s.out_room limbs the result's), the frame st (s.need above it):
// its value, the twos put back
fx fact_run(const fshape &s, frame &st, limb *buf) noexcept {
    const int64_t e2 = int64_t(s.N - uint64_t(std::popcount(s.N)));   // N! = odd(N!) 2^e2
    if (s.direct) {   // odd(min(N, 25)!) from the table, then the odd parts into words (by pairs: their product off the
                      // word's chain), words by single-limb steps
        limb *R = buf;
        size_t rn = 1;
        R[0] = oddfac_table[sbn4::algo::min<uint64_t>(s.N, fact_table_max)];   // (odd(25!) from the table)
        auto odd = [](uint64_t k) { return k >> std::countr_zero(k); };
        for (uint64_t k = fact_table_max + 1; k <= s.N;) {
            limb W = odd(k++), W2;
            for (; k < s.N && !__builtin_mul_overflow(W, odd(k) * odd(k + 1), &W2); k += 2) W = W2;
            for (; k <= s.N && !__builtin_mul_overflow(W, odd(k), &W2); ++k) W = W2;
            if (const limb c = core::mul_1(R, R, rn, W)) R[rn++] = c;
        }
        const unsigned sh = unsigned(e2 & 63);
        if (sh) {
            limb cy = 0;
            for (size_t i = 0; i < rn; ++i) {
                const limb w = R[i];
                R[i] = (w << sh) | cy, cy = w >> (64 - sh);
            }
            if (cy) R[rn++] = cy;
        }
        return fx{R, int64_t(rn) + (e2 >> 6), uint64_t(rn)};
    }
    limb *at = buf;
    auto take = [&](size_t n) { limb *p = at; at += al8(n); return p; };
    limb *out = take(s.out_room), *Ra = take(s.room_r), *Rb = take(s.room_r), *S = take(s.room_s);
    fact_counter c{s, exec{st}, tree_rule(), {}, {}, {}, {}, {take(s.room_t), take(s.room_t)}, take(s.leaf_room)};
    for (unsigned i = 0; i < s.A; ++i) c.B[i] = take(s.cap[i] + 1), c.full[i] = false;
    c.full[s.A] = false;
    c.L[0] = 1;
    const uint64_t *bits = odd_prime_bits.data();
    if (s.bitmap_words) {   // the odd primes up to N into a bitmap, chunk by chunk
        uint64_t *bm = take(s.bitmap_words), *pb = take(s.pcap);
        std::memset(bm, 0, s.bitmap_words * 8);
        nt::prime_limits pl;
        for (uint64_t x = 0; x < s.N; x += s.chunk) {
            nt::prime_sieve_plan pp;
            if (!nt::prime_sieve_query(x + 1, sbn4::algo::min(x + s.chunk, s.N) + 1, pl, pp).ok()) continue;   // (never: quoted)
            const uint64_t k = sbn4::algo::min(nt::prime_sieve_generate(pp, exec{st}, pb, s.pcap), s.pcap);
            for (uint64_t i = 0; i < k; ++i)
                if (pb[i] & 1) bm[pb[i] >> 7] |= uint64_t(1) << ((pb[i] >> 1) & 63);
        }
        bits = bm;
    }
    limb *R = Ra, *X = Rb;
    R[0] = oddfac_table[s.N >> s.J];
    size_t rn = 1;
    int64_t er = 0;
    for (unsigned j = s.J; j-- > 0;) {
        const uint64_t m = s.N >> j, q = isqrt_u64(m);
        // odd(swing(m)): the primes with floor(m / p) odd above sqrt(m), then p^e_p
        for (uint64_t k = 1; m / k > q; k += 2) fact_primes(bits, sbn4::algo::max(m / (k + 1), q), m / k, [&](uint64_t p) { c.factor(p); });
        fact_primes(bits, 2, q, [&](uint64_t p) {
            unsigned e = 0;
            for (uint64_t t = m / p; t; t /= p) e += unsigned(t & 1);
            if (e) {
                limb f = 1;
                for (unsigned i = 0; i < e; ++i) f *= p;
                c.factor(f);
            }
        });
        int64_t es = 0;
        const size_t sn = c.finish(S, es);
        // R^2 (at LR[j + 1]), cut; times S (at min(2 LR[j + 1], K) x LS[j]), cut
        fact_pad(R, rn, s.LR[j + 1]);
        plan::mul_by_rule(exec{st}, X, R, s.LR[j + 1], R, s.LR[j + 1], true, c.r);
        size_t xn = trim(X, 2 * s.LR[j + 1]);
        int64_t ex = 2 * er;
        fact_cut(X, xn, ex, s.K);
        const size_t a = sbn4::algo::min(2 * s.LR[j + 1], s.K);
        fact_pad(X, xn, a), fact_pad(S, sn, s.LS[j]);
        plan::mul_by_rule(exec{st}, R, X, a, S, s.LS[j], false, c.r);
        rn = trim(R, a + s.LS[j]), er = ex + es;
        fact_cut(R, rn, er, s.K);
    }
    // N! = odd(N!) 2^(64 er) 2^e2
    const unsigned sh = unsigned(e2 & 63);
    limb cy = 0;
    for (size_t i = 0; i < rn; ++i) {
        const limb w = R[i];
        out[i] = sh ? (w << sh) | cy : w;
        cy = sh ? w >> (64 - sh) : 0;
    }
    if (cy) out[rn++] = cy;
    return fx{out, int64_t(rn) + er + (e2 >> 6), uint64_t(rn)};
}
