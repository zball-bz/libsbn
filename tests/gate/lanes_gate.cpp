// SPDX-License-Identifier: LGPL-3.0-or-later
// The 8-lane Montgomery rings (nt/lanes.hpp; docs/design/factor.md 3.2, 5): for D = 1, 2, strict and lazy, the
// kernel (nt/avx512/lanes.hpp) against the portable reference bit for bit after every operation, and both against
// independent residue arithmetic (u128 products and remainders; for D = 2 shift-and-add modulo n): one and R^2 mod n,
// mul, sqr, add, sub, select, canonical, to, from, is_zero, equal over random programs on per-lane moduli of every
// size (1, 3, 2^k +- small, the largest allowed, around 2^52 and 2^64), with raw inputs at the ends of [0, N) (N = n,
// lazy 2 n) and with zero low digits (m = 0); every value's digits below 2^52 and the value below N; lane_setup
// refusing even and too large moduli; rotate on raw digits.
#include "nt/lanes.hpp"
#include "support/gate.hpp"
#include <cstring>

using namespace sbn4::nt;
using u128 = unsigned __int128;

namespace {

u128 mulmod_ref(u128 a, u128 b, u128 n) {   // a, b < n < 2^104
    u128 r = 0;
    for (int i = 103; i >= 0; --i) {
        r <<= 1;
        if (r >= n) r -= n;
        if (b >> i & 1) {
            r += a;
            if (r >= n) r -= n;
        }
    }
    return r;
}
u128 mulmod(u128 a, u128 b, u128 n) {
    if (n >> 52 == 0) return u128(uint64_t(a)) * uint64_t(b) % n;   // a, b < 2^52: the product fits
    return mulmod_ref(a, b, n);
}
u128 halve(u128 v, unsigned k, u128 n) {   // v 2^-k mod n, v < n odd n
    for (unsigned i = 0; i < k; ++i) v = (v & 1) ? (v + n) >> 1 : v >> 1;
    return v;
}
u128 bits_of(gate::rng &g, unsigned b) {   // uniform below 2^b
    const u128 x = (u128(g()) << 64) | g();
    return b >= 128 ? x : x & ((u128(1) << b) - 1);
}

template <unsigned D>
u128 lane_of(const uint64_t *p, unsigned l) {
    u128 v = 0;
    for (unsigned j = 0; j < D; ++j) v |= u128(p[8 * j + l]) << (52 * j);
    return v;
}
template <unsigned D>
void put_lane(uint64_t *p, unsigned l, u128 v) {
    for (unsigned j = 0; j < D; ++j) p[8 * j + l] = uint64_t(v >> (52 * j)) & digit_mask;
}

u128 pick_modulus(gate::rng &g, unsigned bits) {
    const unsigned kind = unsigned(g.below(10));
    u128 n;
    switch (kind) {
    case 0: n = 1 + 2 * g.below(3); break;                                         // 1, 3, 5
    case 1: n = (u128(1) << bits) - 1 - 2 * u128(g.below(4)); break;               // the largest
    case 2: n = (u128(1) << (bits - 1)) + 1 + 2 * u128(g.below(4)); break;          // just above the top bit
    case 3: {                                                                       // around 2^52, 2^64, 2^k
        const unsigned k = bits > 64 ? (g.below(2) ? 52 : 64) : unsigned(2 + g.below(bits - 2));
        n = (u128(1) << k) + (g.below(2) ? 1 : u128(0) - 1) * (1 + 2 * u128(g.below(8)));
        break;
    }
    default: n = bits_of(g, 1 + unsigned(g.below(bits))); break;
    }
    n |= 1;
    if (n >> bits) n = (u128(1) << bits) - 1;
    return n;
}

template <unsigned D, bool Lazy>
bool run(gate::rng &g, unsigned rings, unsigned ops, unsigned &done) {
    using K = kernel::ring8<D, Lazy>;
    using P = portable::ring8<D, Lazy>;
    constexpr unsigned bits = 52 * D - (Lazy ? 2 : 0);
    bool ok = true;
    // lane_setup refuses even moduli and moduli at or above 2^bits
    {
        u128 n[8] = {3, 5, 7, 9, 11, 13, 15, 17};
        lane_moduli<D> c;
        ok = ok && lane_setup<D, Lazy>(n, c);
        n[3] = 8;
        ok = ok && !lane_setup<D, Lazy>(n, c);
        n[3] = (u128(1) << bits) + 1;
        ok = ok && !lane_setup<D, Lazy>(n, c);
        n[3] = (u128(1) << bits) - 1;
        ok = ok && lane_setup<D, Lazy>(n, c);
    }
    for (unsigned t = 0; t < rings; ++t) {
        u128 n[8];
        for (unsigned l = 0; l < 8; ++l) n[l] = pick_modulus(g, bits);
        lane_moduli<D> c;
        if (!lane_setup<D, Lazy>(n, c)) return false;
        const K k(c);
        const P p(c);
        const u128 R = u128(1) << (52 * D);
        uint64_t a[D * 8], b[D * 8];
        auto same = [&](const typename K::value &x, const typename P::value &y) {
            K::store(x, a), P::store(y, b);
            return std::memcmp(a, b, sizeof a) == 0;
        };
        // one and R^2 mod n
        ok = ok && same(k.one, p.one) && same(k.r2, p.r2);
        K::store(k.r2, a);
        uint64_t o[D * 8];
        K::store(k.one, o);
        for (unsigned l = 0; l < 8; ++l) {
            const u128 one = R % n[l];
            ok = ok && lane_of<D>(o, l) == one && lane_of<D>(a, l) == (n[l] == 1 ? 0 : mulmod(one, one, n[l]));
        }
        // four slots: the kernel's value, the reference's, and the residue each lane stands for
        struct slot {
            typename K::value kv;
            typename P::value pv;
            u128 r[8];
        } s[4];
        const u128 N1 = Lazy ? 2 : 1;
        auto check = [&](const slot &x) {   // digits, bounds, the same digits, from() = the residue
            bool good = same(x.kv, x.pv);
            K::store(x.kv, a);
            for (unsigned i = 0; i < D * 8; ++i) good = good && a[i] <= digit_mask;
            for (unsigned l = 0; l < 8; ++l) good = good && lane_of<D>(a, l) < N1 * n[l];
            const typename K::value f = k.from(x.kv);
            good = good && same(f, p.from(x.pv));
            K::store(f, a);
            for (unsigned l = 0; l < 8; ++l) good = good && lane_of<D>(a, l) == x.r[l];
            return good;
        };
        auto raw = [&](slot &x) {   // digits v in [0, N): the ends, zero low digits, random
            for (unsigned l = 0; l < 8; ++l) {
                const u128 top = N1 * n[l];
                u128 v;
                switch (g.below(6)) {
                case 0: v = top - 1; break;
                case 1: v = 0; break;
                case 2: v = n[l] - 1; break;
                case 3: v = Lazy ? n[l] : n[l] / 2; break;
                case 4: v = (bits_of(g, 128) % top) & ~u128(digit_mask); break;
                default: v = bits_of(g, 128) % top; break;
                }
                put_lane<D>(a, l, v);
                x.r[l] = halve(v % n[l], 52 * D, n[l]);
            }
            x.kv = K::load(a), x.pv = P::load(a);
        };
        auto fresh = [&](slot &x) {   // to(x) of digits x < R
            for (unsigned l = 0; l < 8; ++l) {
                const u128 v = bits_of(g, 52 * D);
                put_lane<D>(a, l, v);
                x.r[l] = v % n[l];
            }
            x.kv = k.to(K::load(a)), x.pv = p.to(P::load(a));
        };
        for (slot &x : s) fresh(x);
        bool prog = true;
        for (unsigned step = 0; step < ops; ++step) {
            const unsigned op = unsigned(g.below(11)), i = unsigned(g.below(4)), j = unsigned(g.below(4)),
                           d = unsigned(g.below(4));
            slot r;
            switch (op) {
            case 0:
                r.kv = k.mul(s[i].kv, s[j].kv), r.pv = p.mul(s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = mulmod(s[i].r[l], s[j].r[l], n[l]);
                break;
            case 1:
                r.kv = k.sqr(s[i].kv), r.pv = p.sqr(s[i].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = mulmod(s[i].r[l], s[i].r[l], n[l]);
                break;
            case 2:
                r.kv = k.add(s[i].kv, s[j].kv), r.pv = p.add(s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = (s[i].r[l] + s[j].r[l]) % n[l];
                break;
            case 3:
                r.kv = k.sub(s[i].kv, s[j].kv), r.pv = p.sub(s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = (s[i].r[l] + n[l] - s[j].r[l]) % n[l];
                break;
            case 4: {
                const uint8_t m = uint8_t(g());
                r.kv = K::select(m, s[i].kv, s[j].kv), r.pv = P::select(m, s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = (m >> l & 1) ? s[i].r[l] : s[j].r[l];
                break;
            }
            case 5: {
                r.kv = k.canonical(s[i].kv), r.pv = p.canonical(s[i].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = s[i].r[l];
                K::store(r.kv, a);
                for (unsigned l = 0; l < 8; ++l) prog = prog && lane_of<D>(a, l) < n[l];
                break;
            }
            case 6: raw(r); break;
            case 7: fresh(r); break;
            case 8: {   // the same residue in another representation: (s_i + s_j) - s_j
                r.kv = k.sub(k.add(s[i].kv, s[j].kv), s[j].kv), r.pv = p.sub(p.add(s[i].pv, s[j].pv), s[j].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = s[i].r[l];
                prog = prog && k.equal(r.kv, s[i].kv) == 0xff && p.equal(r.pv, s[i].pv) == 0xff;
                break;
            }
            case 9:
                r.kv = k.sub(s[i].kv, s[i].kv), r.pv = p.sub(s[i].pv, s[i].pv);
                for (unsigned l = 0; l < 8; ++l) r.r[l] = 0;
                prog = prog && k.is_zero(r.kv) == 0xff && p.is_zero(r.pv) == 0xff;
                break;
            default:   // one, zero, n - 1 in Montgomery form
                if (g.below(2)) {
                    r.kv = k.one, r.pv = p.one;
                    for (unsigned l = 0; l < 8; ++l) r.r[l] = n[l] == 1 ? 0 : 1;
                } else {
                    for (unsigned l = 0; l < 8; ++l) put_lane<D>(a, l, n[l] - 1), r.r[l] = n[l] - 1;
                    r.kv = k.to(K::load(a)), r.pv = p.to(P::load(a));
                }
                break;
            }
            prog = prog && check(r);
            uint8_t zk = k.is_zero(r.kv), zp = p.is_zero(r.pv), ek = k.equal(r.kv, s[j].kv), ep = p.equal(r.pv, s[j].pv);
            uint8_t zr = 0, er = 0;
            for (unsigned l = 0; l < 8; ++l) zr |= uint8_t(r.r[l] == 0) << l, er |= uint8_t(r.r[l] == s[j].r[l]) << l;
            prog = prog && zk == zr && zp == zr && ek == er && ep == er;
            s[d] = r;
            ++done;
        }
        ok = ok && prog;
    }
    return ok;
}

// rotate<K>: lane l takes lane (l + K) mod 8, digits as they are, in the kernel and the reference
template <unsigned D, unsigned K>
bool rotates(gate::rng &g) {
    using KR = kernel::ring8<D, false>;
    using PR = portable::ring8<D, false>;
    uint64_t a[8 * D], kb[8 * D], pb[8 * D];
    for (auto &x : a) x = g() & digit_mask;
    KR::store(KR::template rotate<K>(KR::load(a)), kb);
    PR::store(PR::template rotate<K>(PR::load(a)), pb);
    bool ok = true;
    for (unsigned j = 0; j < D; ++j)
        for (unsigned l = 0; l < 8; ++l) ok = ok && kb[8 * j + l] == a[8 * j + ((l + K) & 7)] && pb[8 * j + l] == kb[8 * j + l];
    return ok;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0x1a9e'5008);
    unsigned done = 0;
    CHECK((run<1, false>(g, 300, 200, done)));
    CHECK((run<1, true>(g, 300, 200, done)));
    CHECK((run<2, false>(g, 200, 150, done)));
    CHECK((run<2, true>(g, 200, 150, done)));
    CHECK((rotates<1, 1>(g) && rotates<1, 2>(g) && rotates<1, 4>(g) && rotates<2, 1>(g) && rotates<2, 2>(g) &&
           rotates<2, 4>(g)));
    std::printf("lanes_gate: ring8 D = 1, 2, strict and lazy, kernel = reference = residues over %u operations; "
                "%.2f s\n",
                done, gate::seconds() - t0);
    return gate::finish("lanes_gate");
}
