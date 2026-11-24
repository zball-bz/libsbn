// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). U's odd parts (gamma.md 2.3) and a
// leaf batch, term by term from the left. Before it: series/harmonic_lcm.inc; after it: series/harmonic_merge.inc.

// ---- U's odd parts (gamma.md 2.3): u(len) = odd^(2 len) for n = odd 2^m ----

// the room of u(len): its bits rounded up
uint64_t u_room(uint64_t odd, uint64_t len) noexcept {
    return limbs_of(2.0 * double(len) * std::log2(double(odd)) * (1 + 1e-12));
}
// u = (odd^2)^len exact into u (room limbs, zero-padded to all of them: n = room, so a product reads it in place and
// never pads it, and a fork's parts share it): squarings from the top bit of len, odd^2 a word (odd < 2^16)
void odd_power(hctx &c, value &u, uint64_t room, uint64_t odd, uint64_t len) noexcept {
    const auto k = c.save();
    const uint64_t half = grid_up(room / 2 + 2);   // the base of the last squaring at most (on the rooms' grid)
    const uint64_t br = sbn4::algo::max(room, 2 * half) + 8;
    value x = make(c, br), y = make(c, br);
    if (!c.e) {
        product(c, y, br, x, half, x, half);   // the squares' account (the envelope from a quarter of it)
        c.restore(k);
        return;
    }
    const limb o2 = limb(odd * odd);
    x.p[0] = 1, x.n = 1, x.e2 = 0;
    for (int bit = 63 - __builtin_clzll(len); bit >= 0; --bit) {
        if (x.n > 1 || x.p[0] > 1) {
            product(c, y, br, x, half, x, half);
            std::swap(x, y);
        }
        if (len >> bit & 1) {
            const limb cy = core::mul_1(x.p, x.p, x.n, o2);
            if (cy) x.p[x.n++] = cy;
        }
    }
    SBN4_INVARIANT(x.n <= room, "harmonic: u within its room");
    std::memcpy(u.p, x.p, x.n * 8);
    std::memset(u.p + x.n, 0, (room - x.n) * 8);
    u.n = room, u.e2 = 0;
    c.restore(k);
}
// The odd powers a block's merges take: a merge at depth d has a left child of floor(len / 2) terms, len in
// {q, q + 1}, q = floor((b - a) / 2^d) (midpoint halving): two lengths a level at most, built before the block's tree
struct upow_level {
    uint64_t len[2], room[2];
    value v[2];
    unsigned count;
};
struct upow_table {
    upow_level l[max_depth];
};
void upow_build(hctx &c, uint64_t a, uint64_t b, unsigned depth, upow_table &t) noexcept {
    for (unsigned d = 0; d < depth; ++d) {
        upow_level &L = t.l[d];
        L.count = 0;
        const uint64_t q = (b - a) >> d;
        for (uint64_t len : {q / 2, (q + 1) / 2}) {
            if (!len || (L.count && L.len[0] == len)) continue;
            L.len[L.count] = len, L.room[L.count] = u_room(c.odd, len), L.v[L.count] = make(c, L.room[L.count]);
            odd_power(c, L.v[L.count], L.room[L.count], c.odd, len);
            ++L.count;
        }
    }
}
const upow_level *upow_at(const hctx &c, unsigned d) noexcept { return &c.up->l[d]; }
value &upow_of(const hctx &c, unsigned d, uint64_t len, uint64_t &room) noexcept {
    const upow_level *L = upow_at(c, d);
    for (unsigned i = 0; i + 1 < L->count; ++i)
        if (L->len[i] == len) return room = L->room[i], const_cast<value &>(L->v[i]);
    SBN4_INVARIANT(L->count && L->len[L->count - 1] == len, "harmonic: a merge's odd power in the block's table");
    return room = L->room[L->count - 1], const_cast<value &>(L->v[L->count - 1]);
}

// ---- a leaf batch: [a, b) term by term from the left (the merge with a one-term right child (n^2, k, n^2, 1, n^2)):
//   T' = T k^2 + U n^2,  C' = C k + D,  E' = E k^3 + U n^2 C',  D' = D k,  U' = U n^2,
// with U n^2 = odd^(2 (len + 1)) 2^(2m (len + 1)): plain integers, the powers of two added where they fall ----
void addshift_into(value &r, const limb *y, uint64_t yn, uint64_t s, const exec *e) noexcept {   // r += y 2^s (plain integers)
    if (!yn) return;
    const uint64_t q = s / 64, b = s % 64, top = q + yn + (b ? 1 : 0);
    if (r.n < top) {
        if (e && top - r.n >= exec_copy_min) exec_zero(*e, r.p + r.n, top - r.n);
        else std::memset(r.p + r.n, 0, (top - r.n) * 8);
        r.n = top;
    }
    if (!b) {
        const limb cy = e && yn >= exec_copy_min ? plan::exec_add_on(*e, r.p + q, r.n - q, y, yn)
                                                 : [&]() {
                                                       const limb c = core::add_n(r.p + q, r.p + q, y, yn);
                                                       return c && r.n > q + yn ? core::add_1(r.p + q + yn, r.n - q - yn, c) : c;
                                                   }();
        if (cy) r.p[r.n++] = cy;
        return;
    }
    if (yn <= 32) {   // short (the leaf batches' words): branchless shifted pass
        const unsigned rb = unsigned(64 - b);
        limb prev = y[0];
        unsigned char cy = machine::addc(0, r.p[q], prev << b, r.p[q]);
        for (uint64_t i = 1; i < yn; ++i) {
            const limb cur = y[i];
            cy = machine::addc(cy, r.p[q + i], cur << b | prev >> rb, r.p[q + i]);
            prev = cur;
        }
        cy = machine::addc(cy, r.p[q + yn], prev >> rb, r.p[q + yn]);
        if (cy && core::add_1(r.p + top, r.n - top, 1)) r.p[r.n++] = 1;
        while (r.n && !r.p[r.n - 1]) --r.n;
        return;
    }
    if (e && yn >= exec_copy_min) {
        const limb out = plan::exec_add_lshift_on(*e, r.p + q, r.n - q, y, yn, unsigned(b));
        if (out) r.p[r.n++] = out;
        while (r.n && !r.p[r.n - 1]) --r.n;
        return;
    }
    limb cy = 0;
    constexpr uint64_t chunk = 256;
    limb buf[chunk];
    const unsigned rb = unsigned(64 - b);
    for (uint64_t i = 0; i < yn; i += chunk) {
        const uint64_t m = sbn4::algo::min(chunk, yn - i);
        buf[0] = y[i] << b | (i ? y[i - 1] >> rb : 0);
        for (uint64_t j = 1; j < m; ++j) buf[j] = y[i + j] << b | y[i + j - 1] >> rb;
        cy = core::add_n(r.p + q + i, r.p + q + i, buf, m, cy);
    }
    const limb hi = y[yn - 1] >> rb;
    const unsigned char c1 = machine::addc(0, r.p[q + yn], hi, r.p[q + yn]);
    const unsigned char c2 = machine::addc(0, r.p[q + yn], cy, r.p[q + yn]);
    if ((c1 | c2) && core::add_1(r.p + top, r.n - top, 1)) r.p[r.n++] = 1;
    while (r.n && !r.p[r.n - 1]) --r.n;
}
// K *= p^(sum - max) of v_p over [a, b) (the batch's multiples of p only): constant divisors (multiplications) for the
// primes a 16-term batch repeats, a generic one past them
inline void leaf_excess_p(uint64_t p, uint64_t a, uint64_t b, u128 &K) noexcept {
    uint64_t sum = 0, mx = 0;
    for (uint64_t k = a + (p - a % p) % p; k < b; k += p) {
        uint64_t v = 1, x = k / p;
        while (x % p == 0) x /= p, ++v;
        sum += v, mx = sbn4::algo::max(mx, v);
    }
    for (uint64_t j = mx; j < sum; ++j) K *= p;
}
template <uint64_t... P> inline void leaf_excess(uint64_t a, uint64_t b, u128 &K) noexcept {
    auto one = [&](auto pc) {
        constexpr uint64_t p = decltype(pc)::value;
        if (p >= b - a) return;
        uint64_t sum = 0, mx = 0;
        for (uint64_t k = a + (p - a % p) % p; k < b; k += p) {
            uint64_t v = 1, x = k / p;
            while (x % p == 0) x /= p, ++v;
            sum += v, mx = sbn4::algo::max(mx, v);
        }
        for (uint64_t j = mx; j < sum; ++j) K *= p;
    };
    (one(std::integral_constant<uint64_t, P>{}), ...);
}
void leaf_batch(hctx &c, uint64_t a, uint64_t b, hval &out) noexcept {
    if (!c.e) {   // the account: the odd power's word and nothing else (the outputs are the caller's)
        return;
    }
    value &d = out.v[D], &t = out.v[T], &cc = out.v[C], &e = out.v[E];
    const uint64_t n2 = c.n * c.n;   // n < 2^32 (gamma.md 8: n about 0.29 digits)
    const uint64_t odd2 = c.odd * c.odd;
    // the first term: (U, D, T, C, E) = (n^2, a, n^2, 1, n^2)
    d.p[0] = a, d.n = 1, d.e2 = 0;
    t.p[0] = n2, t.n = 1, t.e2 = 0;
    cc.p[0] = 1, cc.n = 1, cc.e2 = 0;
    e.p[0] = n2, e.n = 1, e.e2 = 0;
    // U's odd part (odd^(2 len)): a few limbs (a batch of at most 16 terms, odd below 2^16)
    limb uo[66];
    uint64_t un = 1;
    uo[0] = odd2;
    uint64_t len = 1;
    limb tmp[512];
    for (uint64_t k = a + 1; k < b; ++k, ++len) {
        const uint64_t sh = 2 * uint64_t(c.m) * (len + 1);   // U n^2's power of two
        // u2 = U n^2's odd part: uo * odd^2
        limb u2[66];
        uint64_t u2n = un;
        std::memcpy(u2, uo, un * 8);
        if (c.odd > 1) {
            const limb cy = core::mul_1(u2, u2, u2n, odd2);
            if (cy) u2[u2n++] = cy;
        }
        // C' = C k + D
        {
            const limb cy = core::mul_1(cc.p, cc.p, cc.n, k);
            if (cy) cc.p[cc.n++] = cy;
            if (cc.n < d.n) std::memset(cc.p + cc.n, 0, (d.n - cc.n) * 8), cc.n = d.n;
            const limb c2 = core::add_n(cc.p, cc.p, d.p, d.n);
            if (c2 && core::add_1(cc.p + d.n, cc.n - d.n, c2)) cc.p[cc.n++] = 1;
            trim(cc);
        }
        // T' = T k^2 + u2 2^sh (k < 2^32: k^2 a word)
        {
            const limb cy = core::mul_1(t.p, t.p, t.n, limb(k * k));
            if (cy) t.p[t.n++] = cy;
            addshift_into(t, u2, u2n, sh);
        }
        // E' = E k^3 + u2 C' 2^sh
        {
            limb cy = core::mul_1(e.p, e.p, e.n, k);
            if (cy) e.p[e.n++] = cy;
            cy = core::mul_1(e.p, e.p, e.n, limb(u128(k) * k));
            if (cy) e.p[e.n++] = cy;
            // u2 C' (u2 a few limbs)
            uint64_t pn = cc.n + u2n;
            if (u2n == 1) {
                tmp[cc.n] = core::mul_1(tmp, cc.p, cc.n, u2[0]);
                pn = cc.n + 1;
            } else
                core::mul_basecase(tmp, cc.n >= u2n ? cc.p : u2, sbn4::algo::max(cc.n, u2n), cc.n >= u2n ? u2 : cc.p, sbn4::algo::min(cc.n, u2n));
            while (pn && !tmp[pn - 1]) --pn;
            addshift_into(e, tmp, pn, sh);
        }
        // D' = D k; U' = U n^2
        {
            const limb cy = core::mul_1(d.p, d.p, d.n, k);
            if (cy) d.p[d.n++] = cy;
        }
        std::memcpy(uo, u2, u2n * 8), un = u2n;
    }
    // the powers of two of the first term's U (the products' U = n^2 per term: 2^(2m) each) are in T and E already:
    // T and E carry U's twos where they fall; strip the trailing zeros of all four into e2
    for (value *v : {&d, &t, &cc, &e}) {
        uint64_t z = 0;
        while (z < v->n && !v->p[z]) ++z;
        cut_below(*v, v->e2 + int64_t(64 * z));
        if (!v->n) continue;
        const unsigned s = unsigned(__builtin_ctzll(v->p[0]));
        if (s) {
            for (uint64_t i = 0; i + 1 < v->n; ++i) v->p[i] = v->p[i] >> s | v->p[i + 1] << (64 - s);
            v->p[v->n - 1] >>= s;
            v->e2 += s;
            trim(*v);
        }
    }
    if (!c.lcm) return;
    // the lcm's form (gamma.md 13.4 item 5): M = D / K, C / K, E / K for K the odd primes' excess over the batch's lcm
    // (only primes below its length repeat: 3 .. 13 for 16 terms, K below 2^42 there)
    u128 K = 1;
    if (c.lcm >= 13) leaf_excess<3, 5, 7, 11, 13>(a, b, K);
    for (unsigned i = 5; i < odd_prime_count && odd_primes.p[i] < b - a && odd_primes.p[i] <= c.lcm; ++i)
        leaf_excess_p(odd_primes.p[i], a, b, K);   // (longer batches: a generic divisor)
    if (c.lcm < 13)
        for (unsigned i = 0; i < 5 && odd_primes.p[i] < b - a && odd_primes.p[i] <= c.lcm; ++i)
            leaf_excess_p(odd_primes.p[i], a, b, K);
    SBN4_INVARIANT(!(K >> 64), "harmonic: a leaf batch's excess a word");
    value &mm = out.v[M];
    std::memcpy(mm.p, d.p, d.n * 8), mm.n = d.n, mm.e2 = d.e2, mm.neg = 0;
    if (K == 1) return;
    const limb k1 = limb(K);
    limb *vs[3] = {mm.p, cc.p, e.p};
    uint64_t vn[3] = {mm.n, cc.n, e.n};
    cancel_div_many(vs, vn, 3, &k1, 1);
    mm.n = vn[0], cc.n = vn[1], e.n = vn[2];
    trim(mm), trim(cc), trim(e);
}
