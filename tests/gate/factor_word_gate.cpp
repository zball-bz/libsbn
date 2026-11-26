// SPDX-License-Identifier: LGPL-3.0-or-later
// Factorization of words below 2^104 (nt/factor.hpp; docs/design/factor.md 4, 5): every result checked on its own:
// the entries' product is n (no overflow), the primes ascend and differ, each is prime by an independent reference
// (Horner products modulo n: deterministic Miller-Rabin to 13 bases below psi_13, Baillie-PSW above), the proof
// value matches (proven below psi_13, probable above, never composite_unfactored). Inputs: every n to 20000; random n
// of every bit length to 104; balanced semiprimes of every size (rho below 2^40, every ECM class above); prime powers
// (squares, cubes, fifth and seventh powers of primes above 1031, p^2 q); products of three and four primes of
// similar size; smooth numbers times a large prime; Chernick Carmichael numbers; 2^k; random primes; n = 0 and
// n >= 2^104; factor_words = factor_word on arrays; PRAC = the ladder for every prime of the chain table on every
// ring kind; the switches (the ladder, 1 .. 4 vectors, rho or ECM only, rho on lanes, no ramp or a slow one, stage 2
// with a branch per baby) factor correctly;
// trial division with every odd prime below 16384 in every lane and every chunk count, at the default and the largest
// bound; words below 2^32 to their square root and perfect powers by residues, each on and off, on products of
// primes above 16381 and on powers at the size bounds.
#include "nt/ecm_lanes.hpp"
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include "nt/gen/ecm_tables.hpp"
#include "support/gate.hpp"
#include <vector>

using namespace sbn4::nt;
using u128 = unsigned __int128;

namespace {

u128 ref_mul(u128 a, u128 b, u128 n) {
    if (n >> 64 == 0) return u128(uint64_t(a)) * uint64_t(b) % n;
    u128 r = 0;
    for (int i = 4; i >= 0; --i) r = ((r << 23) + a * ((b >> (23 * i)) & ((1u << 23) - 1))) % n;
    return r;
}
u128 ref_pow(u128 a, u128 e, u128 n) {
    u128 r = 1 % n;
    for (a %= n; e; e >>= 1, a = ref_mul(a, a, n))
        if (e & 1) r = ref_mul(r, a, n);
    return r;
}
bool ref_sprp(u128 n, u128 a) {
    u128 d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    u128 x = ref_pow(a, d, n);
    if (x == 1 || x == n - 1) return true;
    for (unsigned i = 1; i < s; ++i)
        if ((x = ref_mul(x, x, n)) == n - 1) return true;
    return false;
}
int ref_jacobi(u128 a, u128 n) {
    a %= n;
    int t = 1;
    while (a != 0) {
        while (!(a & 1)) {
            a >>= 1;
            const unsigned r = unsigned(n % 8);
            if (r == 3 || r == 5) t = -t;
        }
        const u128 tmp = a;
        a = n, n = tmp;
        if (a % 4 == 3 && n % 4 == 3) t = -t;
        a %= n;
    }
    return n == 1 ? t : 0;
}
bool ref_lucas(u128 n) {   // extra strong, U and V by doubling
    uint64_t q = uint64_t(__builtin_sqrt(double(n)));
    while (u128(q) * q > n) --q;
    while (u128(q + 1) * (q + 1) <= n) ++q;
    if (u128(q) * q == n) return false;
    uint32_t P = 3;
    for (;; ++P) {
        const int j = ref_jacobi(u128(P) * P - 4, n);
        if (j == -1) break;
        if (j == 0) return false;
    }
    const u128 D = (u128(P) * P - 4) % n, inv2 = (n + 1) / 2;
    u128 d = n + 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    u128 U = 0, V = 2;
    for (int i = 127; i >= 0; --i) {
        if (!(d >> i)) continue;
        const u128 U2 = ref_mul(U, V, n), V2 = (ref_mul(V, V, n) + n - 2) % n;
        U = U2, V = V2;
        if (d >> i & 1) {
            const u128 Un = ref_mul((ref_mul(P % n, U, n) + V) % n, inv2, n);
            const u128 Vn = ref_mul((ref_mul(D, U, n) + ref_mul(P % n, V, n)) % n, inv2, n);
            U = Un, V = Vn;
        }
    }
    if (U == 0 && (V == 2 || V == n - 2)) return true;
    for (unsigned r = 0; r + 1 < s; ++r) {
        if (V == 0) return true;
        V = (ref_mul(V, V, n) + n - 2) % n;
    }
    return false;
}
bool ref_prime(u128 n) {
    if (n < 2) return false;
    for (u128 p = 2; p <= 53; ++p)
        if (n % p == 0) return n == p;
    if (n < 59 * 59) return true;
    if (n < psi_13) {
        for (u128 a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41})
            if (!ref_sprp(n, a)) return false;
        return true;
    }
    return ref_sprp(n, 2) && ref_lucas(n);
}

u128 rnd_bits(gate::rng &g, unsigned b) {   // exactly b bits
    const u128 x = (u128(g()) << 64) | g();
    return b >= 128 ? x : (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1));
}
u128 rnd_prime(gate::rng &g, unsigned b) {
    if (b < 2) b = 2;
    for (;;) {
        const u128 x = b == 2 ? 2 + g.below(2) : rnd_bits(g, b) | 1;
        if (ref_prime(x)) return x;
    }
}

// [p]P by affine PRAC = by projective ladder (and projective PRAC), plus D=210 baby/giant points = ladder,
// plus batch_inv_8 / batch_inv_array / batch_inv_lanes_time checks on ring R
template <class Ring>
bool ecm_primitives_match(u128 n, gate::rng &g) {
    lane_moduli<Ring::digits> c;
    if (!lane_setup_same<Ring::digits, Ring::lazy>(n, c)) return false;
    const Ring r(c, true);
    uint32_t s[8];
    for (auto &x : s) x = 11 + uint32_t(g.below(100000));
    xpoint<Ring> P[1];
    typename Ring::value A24[1], C24[1];
    suyama(r, s, P[0], A24[0], C24[0]);

    // Check affine conversion a24 = A24 / C24 via batch_inv_8 against invmod_odd
    typename Ring::value invC;
    u128 fac = 0;
    const bool inv_ok = batch_inv_8(r, C24[0], n, invC, fac);
    if (!inv_ok) return fac > 1 && fac < n && n % fac == 0;
    uint64_t cd[Ring::digits * 8], id[Ring::digits * 8];
    Ring::store(r.from(C24[0]), cd);
    Ring::store(r.from(invC), id);
    for (unsigned l = 0; l < 8; ++l) {
        u128 cv = 0, iv = 0;
        for (unsigned j = 0; j < Ring::digits; ++j)
            cv |= u128(cd[8 * j + l]) << (52 * j), iv |= u128(id[8 * j + l]) << (52 * j);
        if (ref_mul(cv, iv, n) != 1) return false;
    }

    // Check batch_inv_array on arrays of K = 11 and K = 64 vectors
    typename Ring::value zv[64], zi[64];
    for (unsigned k = 0; k < 64; ++k) {
        uint32_t vs[8];
        for (unsigned l = 0; l < 8; ++l) vs[l] = 3 + uint32_t(g.below(10000));
        zv[k] = small_multiple(r, vs, 15);
    }
    if (!batch_inv_array(r, zv, 11, n, zi, fac)) return fac > 1 && fac < n && n % fac == 0;
    for (unsigned k = 0; k < 11; ++k)
        if (r.equal(r.mul(zv[k], zi[k]), r.one) != 0xff) return false;
    if (!batch_inv_array(r, zv, 64, n, zi, fac)) return fac > 1 && fac < n && n % fac == 0;
    for (unsigned k = 0; k < 64; ++k)
        if (r.equal(r.mul(zv[k], zi[k]), r.one) != 0xff) return false;

    const curve_aff<Ring> Caff[1] = {{r.mul(A24[0], invC)}};
    bool ok = true;
    for (unsigned i = 0; i < gen::prac_count; ++i) {
        const unsigned p = gen::prac_p[i];
        xpoint<Ring> A[1] = {P[0]}, A_aff[1] = {P[0]}, R0[1], R1[1];
        prac(r, A, p, gen::prac_r[i], A24, C24);
        prac_c(r, A_aff, p, gen::prac_r[i], Caff);
        const uint64_t k[1] = {p};
        ladder(r, R0, R1, P, A24, C24, k, 32 - unsigned(__builtin_clz(p)));
        ok = ok && r.equal(r.mul(A[0].X, R0[0].Z), r.mul(R0[0].X, A[0].Z)) == 0xff;
        ok = ok && r.equal(r.mul(A_aff[0].X, R0[0].Z), r.mul(R0[0].X, A_aff[0].Z)) == 0xff;
    }

    // Check D = 210 baby chain and S = [210]Q against ladder
    const xpoint<Ring> Q = P[0];
    const xpoint<Ring> Q2 = xdbl(r, Q, Caff[0]);
    const xpoint<Ring> Q3 = xadd(r, Q2, Q, Q);
    const xpoint<Ring> Q5 = xadd(r, Q3, Q2, Q);
    const xpoint<Ring> Q6 = xdbl(r, Q3, Caff[0]);
    xpoint<Ring> c1[18], c5[17];
    c1[0] = Q, c1[1] = xadd(r, Q6, Q, Q5);
    for (unsigned k = 2; k < 18; ++k) c1[k] = xadd(r, c1[k - 1], Q6, c1[k - 2]);
    c5[0] = Q5, c5[1] = xadd(r, Q6, Q5, Q);
    for (unsigned k = 2; k < 17; ++k) c5[k] = xadd(r, c5[k - 1], Q6, c5[k - 2]);
    for (unsigned b = 0; b < gen::stage2_210_babies_count; ++b) {
        const unsigned idx = gen::stage2_210_baby[b];
        const xpoint<Ring> got = (idx % 6 == 1) ? c1[idx / 6] : c5[idx / 6];
        xpoint<Ring> R0[1], R1[1];
        const uint64_t k[1] = {idx};
        if (idx == 1) R0[0] = Q;
        else ladder_c(r, R0, R1, P, Caff, k, 32 - unsigned(__builtin_clz(idx)));
        ok = ok && r.equal(r.mul(got.X, R0[0].Z), r.mul(R0[0].X, got.Z)) == 0xff;
    }
    const xpoint<Ring> Q70 = xdbl(r, c5[5], Caff[0]);
    const xpoint<Ring> Q105 = xadd(r, Q70, c5[5], c5[5]);
    const xpoint<Ring> S210 = xdbl(r, Q105, Caff[0]);
    {
        xpoint<Ring> R0[1], R1[1];
        const uint64_t k[1] = {210};
        ladder_c(r, R0, R1, P, Caff, k, 8);
        ok = ok && r.equal(r.mul(S210.X, R0[0].Z), r.mul(R0[0].X, S210.Z)) == 0xff;
    }
    return ok;
}

template <class Ring>
bool batch_inv_lanes_ok(unsigned bits, gate::rng &g) {
    u128 mod[8];
    for (unsigned l = 0; l < 8; ++l) mod[l] = (rnd_bits(g, bits) | 1);
    lane_moduli<Ring::digits> c;
    if (!lane_setup<Ring::digits, Ring::lazy>(mod, c)) return false;
    const Ring r(c, true);
    typename Ring::value z[64], zi[64];
    for (unsigned i = 0; i < 64; ++i) {
        uint32_t vs[8];
        for (unsigned l = 0; l < 8; ++l) vs[l] = 3 + uint32_t(g.below(5000));
        z[i] = small_multiple(r, vs, 13);
    }
    u128 facs[8] = {};
    uint8_t valid = 0xff;
    batch_inv_lanes_time(r, z, 64, mod, zi, facs, valid);
    for (unsigned i = 0; i < 64; ++i) {
        const typename Ring::value prod = r.mul(z[i], zi[i]);
        const uint8_t eq = r.equal(prod, r.one);
        if ((eq & valid) != valid) return false;
    }
    for (unsigned l = 0; l < 8; ++l)
        if (facs[l] && (facs[l] <= 1 || facs[l] >= mod[l] || mod[l] % facs[l] != 0)) return false;
    return true;
}

unsigned checked = 0;
const factor_plans *plans = nullptr;
bool check(u128 n) {
    word_factor f[word_factor_max + 1];
    const unsigned k = plans ? factor_word_with(n, f, *plans) : factor_word(n, f);
    ++checked;
    if (n == 0) return k == 0;
    if (n >> 104) return k == 1 && f[0].p == n && f[0].e == 1 && f[0].how == proof::composite_unfactored;
    if (k > word_factor_max) return false;
    u128 prod = 1;
    for (unsigned i = 0; i < k; ++i) {
        if (i && f[i - 1].p >= f[i].p) return false;
        if (f[i].e == 0 || !ref_prime(f[i].p)) return false;
        if (f[i].how != (f[i].p < psi_13 ? proof::proven : proof::probable)) return false;
        for (uint32_t e = 0; e < f[i].e; ++e) {
            if (prod > n / f[i].p) return false;
            prod *= f[i].p;
        }
    }
    return prod == n;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0xfac7'0004);
    bool ok = true;
    // every n to 20000, n = 0, the domain's edge
    for (u128 n = 0; n <= 20000; ++n) ok = ok && check(n);
    ok = ok && check(u128(1) << 104) && check(~u128(0)) && check((u128(1) << 104) - 1) && check(u128(1) << 103);
    CHECK(ok);
    // random n of every bit length
    ok = true;
    for (unsigned b = 2; b <= 104; ++b)
        for (int i = 0; i < 6; ++i) ok = ok && check(rnd_bits(g, b));
    CHECK(ok);
    // balanced semiprimes
    ok = true;
    for (unsigned b = 22; b <= 104; b += 2) {
        const int reps = b <= 64 ? 6 : b <= 88 ? 3 : 2;
        for (int i = 0; i < reps; ++i) ok = ok && check(rnd_prime(g, b / 2) * rnd_prime(g, b - b / 2));
    }
    CHECK(ok);
    // prime powers, p^2 q, products of three and four primes, smooth times a prime, Carmichael numbers, 2^k, primes
    ok = true;
    for (int i = 0; i < 20; ++i) {
        const u128 p = rnd_prime(g, 11 + unsigned(g.below(42)));
        for (unsigned k : {2u, 3u, 5u, 7u}) {
            u128 x = 1;
            bool fits = true;
            for (unsigned j = 0; j < k && fits; ++j) fits = x <= (u128(1) << 104) / p, x *= p;
            if (fits && !(x >> 104)) ok = ok && check(x);
        }
        const u128 q = rnd_prime(g, 11 + unsigned(g.below(30)));
        if (!((p * p) >> 104) && p * p <= ((u128(1) << 104) - 1) / q) ok = ok && check(p * p * q);
    }
    for (int i = 0; i < 6; ++i) {
        ok = ok && check(rnd_prime(g, 34) * rnd_prime(g, 34) * rnd_prime(g, 34));
        ok = ok && check(rnd_prime(g, 26) * rnd_prime(g, 26) * rnd_prime(g, 26) * rnd_prime(g, 25));
        u128 smooth = 1;
        while (smooth < (u128(1) << 40)) smooth *= 2 + g.below(1000);
        ok = ok && check(smooth * rnd_prime(g, 50));
    }
    unsigned car = 0;
    for (int i = 0; i < 200000 && car < 10; ++i) {
        const u128 k = u128(g() >> (64 - 10 - g.below(20))) + 1;
        const u128 a = 6 * k + 1, b = 12 * k + 1, c = 18 * k + 1, n = a * b * c;
        if (n >> 104 || !ref_prime(a) || !ref_prime(b) || !ref_prime(c)) continue;
        ++car, ok = ok && check(n);
    }
    for (unsigned k = 1; k < 104; ++k) ok = ok && check(u128(1) << k);
    for (unsigned b = 60; b <= 104; b += 4) ok = ok && check(rnd_prime(g, b));
    CHECK(ok && car == 10);
    // invmod_odd, PRAC affine/projective = ladder, D=210 babies, batch_inv_lanes_time on all ring kinds
    ok = true;
    {
        for (int i = 0; i < 200; ++i) {
            const u128 m64 = rnd_bits(g, 63) | 1, a64 = (rnd_bits(g, 62) | 0) % m64;
            u128 inv = 0;
            const u128 gv = invmod_odd(a64, m64, inv);
            ok = ok && m64 % gv == 0 && (a64 == 0 ? gv == m64 : a64 % gv == 0);
            if (gv == 1) ok = ok && ref_mul(a64, inv, m64) == 1 && inv < m64;
            const u128 m104 = rnd_bits(g, 103) | 1, a104 = rnd_bits(g, 102) % m104;
            const u128 g2 = invmod_odd(a104, m104, inv);
            ok = ok && m104 % g2 == 0 && (a104 == 0 ? g2 == m104 : a104 % g2 == 0);
            if (g2 == 1) ok = ok && ref_mul(a104, inv, m104) == 1 && inv < m104;
        }
        // edge cases for invmod_odd: a = 0, a = 1, shared factor, n = 2^64 - 1
        u128 inv = 0;
        ok = ok && invmod_odd(0, 15, inv) == 15 && invmod_odd(1, 15, inv) == 1 && inv == 1;
        ok = ok && invmod_odd(6, 15, inv) == 3;
        ok = ok && invmod_odd(~uint64_t(0) - 2, ~uint64_t(0), inv) == 1 &&
             u128(uint64_t(~uint64_t(0) - 2)) * uint64_t(inv) % ~uint64_t(0) == 1;
    }
    for (int i = 0; i < 2; ++i) {
        ok = ok && ecm_primitives_match<kernel::ring8<1, true>>(rnd_bits(g, 49) | 1, g);
        ok = ok && ecm_primitives_match<kernel::ring8<1, false>>(rnd_bits(g, 52) | 1, g);
        ok = ok && ecm_primitives_match<kernel::ring8<2, true>>(rnd_bits(g, 90) | 1, g);
        ok = ok && ecm_primitives_match<kernel::ring8<2, false>>(rnd_bits(g, 104) | 1, g);
    }
    ok = ok && ecm_primitives_match<portable::ring8<2, true>>(rnd_bits(g, 80) | 1, g);
    ok = ok && batch_inv_lanes_ok<kernel::ring8<1, true>>(49, g) && batch_inv_lanes_ok<kernel::ring8<2, true>>(90, g) &&
         batch_inv_lanes_ok<portable::ring8<2, true>>(90, g);
    CHECK(ok);
    ok = true;
    for (unsigned variant = 0; variant < 19; ++variant) {
        factor_plans p = factor_defaults();
        if (variant == 18) p.stage2 = ecm_stage2::pairs210, p.affine_a24_bits = 255;
        if (variant == 17) p.mont64_ecm_k = 4, p.affine_a24_bits = 0;
        if (variant == 16) p.mont64_ecm_k = 2, p.affine_a24_bits = 0;
        if (variant == 15) p.stage2 = ecm_stage2::affine210, p.affine_a24_bits = 255;
        if (variant == 14) p.stage2 = ecm_stage2::affine210, p.affine_a24_bits = 0;
        if (variant == 13) p.stage2 = ecm_stage2::affine60, p.affine_a24_bits = 0;
        if (variant == 12) p.stage2 = ecm_stage2::pairs, p.affine_a24_bits = 0;
        if (variant == 11) p.mont_once = false;
        if (variant == 9) p.stage2 = ecm_stage2::branch, p.affine_a24_bits = 255;
        if (variant == 10) p.stage2 = ecm_stage2::branch, p.vectors = 2, p.affine_a24_bits = 0;
        if (variant == 6) p.ramp_step = 0;
        if (variant == 7) p.ramp_min = 0, p.ramp_start = 24, p.ramp_step = 4;
        if (variant == 8) p.rho_bits = 0, p.rho_lanes_bits = 50;
        if (variant == 0) p.stage1 = ecm_stage1::ladder;
        if (variant >= 1 && variant <= 3) p.vectors = uint8_t(variant + 1);
        if (variant == 4) p.rho_bits = 0;
        if (variant == 5) p.rho_bits = 52;
        plans = &p;
        for (unsigned b = 24; b <= 104; b += 8) ok = ok && check(rnd_prime(g, b / 2) * rnd_prime(g, b - b / 2));
        plans = nullptr;
    }
    CHECK(ok);
    // trial division: every odd prime below 16384 (each lane of each group of 16), alone and to powers, times a large
    // prime, so that every chunk count (words of 1 .. 7 16-bit chunks, 20 .. 104 bits) meets every lane; plans with
    // the default bound and the largest
    ok = true;
    for (unsigned variant = 0; variant < 2; ++variant) {
        factor_plans p = factor_defaults();
        p.td_primes = variant ? 1899 : 171;
        plans = &p;
        unsigned b = 20;
        for (u128 q = 3; q < 16384; q += 2) {
            bool prime = true;
            for (u128 d = 3; d * d <= q; d += 2) prime = prime && q % d;
            if (!prime) continue;
            u128 x = q;
            if (g.below(3) == 0) x *= q;
            const unsigned lb = 64 - unsigned(__builtin_clzll(uint64_t(x)));
            b = b >= 104 ? 20 : b + 3;
            if (b > lb + 2) x *= rnd_prime(g, b - lb);
            ok = ok && check(x);
        }
        plans = nullptr;
    }
    CHECK(ok);
    // round 7: words below 2^32 to their square root (td_sqrt) and perfect powers by residues (pp_filter), each on and
    // off: products of two primes in (16381, 65536) (their own squares too) and of a small prime and a large one below
    // 2^32; powers m^k (k = 2 .. 7, m prime or a product of two primes above 16381) at the size bounds 2^28, 2^42,
    // 2^70, 2^98 and near misses m^k +- 2
    ok = true;
    for (unsigned variant = 0; variant < 4; ++variant) {
        factor_plans p = factor_defaults();
        p.td_sqrt = !(variant & 1), p.pp_filter = !(variant & 2);
        plans = &p;
        auto prime_in = [&](uint64_t lo, uint64_t hi) {
            for (;;) {
                const u128 x = (lo + g.below(hi - lo)) | 1;
                if (x < hi && ref_prime(x)) return x;
            }
        };
        for (int i = 0; i < 60; ++i) {
            const u128 a = prime_in(16384, 65536), b = prime_in(16384, (uint64_t(1) << 32) / uint64_t(a));
            ok = ok && check(a * b) && check(a * a);
            ok = ok && check(prime_in(3, 16384) * prime_in(16384, 262144));
        }
        ok = ok && check(u128(65521) * 65519) && check(u128(65521) * 65521) && check(u128(16411) * 16411) &&
             check(u128(16381) * 16411);
        for (unsigned k = 2; k <= 7; ++k)
            for (int i = 0; i < 4; ++i) {
                const u128 m = i < 2 ? prime_in(16384, 20000) : prime_in(16384, 1u << 20) * (i == 3 ? 1 : 3);
                u128 x = 1;
                bool fits = true;
                for (unsigned j = 0; j < k && fits; ++j) fits = x <= ((u128(1) << 104) - 1) / m, x *= m;
                if (!fits) continue;
                ok = ok && check(x) && check(x + 2) && (x < 3 || check(x - 2));
            }
        plans = nullptr;
    }
    CHECK(ok);
    // the perfect power test itself (ECM would factor a missed power too): m^k for every k = 2 .. 7 with m above q0 is
    // found (as a prime k dividing k, the root to the power giving n), at both filters; m^k +- 2, products of two
    // primes and primes are not
    ok = true;
    for (uint32_t q0 : {16411u, 1031u, 13109u})
        for (unsigned k = 2; k <= 7; ++k)
            for (int i = 0; i < 12; ++i) {
                // m prime in [q0, 2^(104 / k)) (half of them below 2^(104 / k - 2), more room), or that times a prime
                // of 17 .. 24 bits when it fits
                const uint64_t top = uint64_t(__builtin_pow(2.0, 104.0 / k - (i & 2 ? 2 : 0)));
                u128 m = 0;
                while (!m) {
                    const u128 c = (q0 + g.below(top - q0)) | 1;
                    if (ref_prime(c)) m = c;
                }
                if (i & 1) m *= rnd_prime(g, 17 + unsigned(g.below(8)));
                u128 x = 1;
                bool fits = true;
                for (unsigned j = 0; j < k && fits; ++j) fits = x <= ((u128(1) << 104) - 1) / m, x *= m;
                if (!fits) continue;
                for (bool filter : {true, false}) {
                    u128 r;
                    unsigned e;
                    bool found = word_perfect_power(x, q0, r, e, filter);
                    u128 back = 1;
                    for (unsigned j = 0; found && j < e; ++j) back *= r;
                    ok = ok && found && k % e == 0 && back == x;
                    for (const u128 y : {x + 2, x - 2, rnd_prime(g, 30) * rnd_prime(g, 30), rnd_prime(g, 60)})
                        ok = ok && !((y & 1) && word_perfect_power(y, q0, r, e, filter));
                }
            }
    CHECK(ok);
    // factor_words = factor_word across diverse sizes, tail-folding, homogeneous semiprimes, batch_rho on/off, edge cases
    ok = true;
    {
        auto verify_batch = [&](const std::vector<u128> &v, const factor_plans *pp) {
            std::vector<word_factor> out(v.size() * word_factor_max);
            std::vector<unsigned> counts(v.size());
            if (pp) factor_words_with(v.data(), v.size(), out.data(), counts.data(), *pp);
            else factor_words(v.data(), v.size(), out.data(), counts.data());
            for (size_t i = 0; i < v.size() && ok; ++i) {
                word_factor f[word_factor_max];
                const unsigned k = pp ? factor_word_with(v[i], f, *pp) : factor_word(v[i], f);
                ok = ok && counts[i] == k;
                for (unsigned j = 0; j < k && ok; ++j)
                    ok = out[word_factor_max * i + j].p == f[j].p && out[word_factor_max * i + j].e == f[j].e &&
                         out[word_factor_max * i + j].how == f[j].how;
            }
        };
        factor_words(nullptr, 0, nullptr, nullptr);
        for (size_t sz : {size_t(1), size_t(2), size_t(7), size_t(8), size_t(9), size_t(15), size_t(16), size_t(31),
                          size_t(37), size_t(65), size_t(133)}) {
            std::vector<u128> v(sz);
            for (size_t i = 0; i < sz; ++i) {
                if (i == 0 && sz >= 8) v[i] = 0;
                else if (i == 1 && sz >= 8) v[i] = 1;
                else if (i == 2 && sz >= 8) v[i] = word_limit;
                else if (i % 5 == 0) v[i] = rnd_prime(g, 20) * rnd_prime(g, 20);
                else if (i % 5 == 1) v[i] = rnd_prime(g, 42) * rnd_prime(g, 44);
                else v[i] = rnd_bits(g, 1 + unsigned(g.below(104)));
            }
            verify_batch(v, nullptr);
        }
        // test batch_rho_bits = 50 on D=1 semiprimes (including tail-folded & >16 batches) and D=2 semiprimes
        factor_plans p_brho = factor_defaults();
        p_brho.batch_rho_bits = 50;
        std::vector<u128> d1(25);
        for (auto &x : d1) x = rnd_prime(g, 20) * rnd_prime(g, 20);
        d1[3] = rnd_prime(g, 16) * rnd_prime(g, 17);
        d1[4] = d1[3];   // duplicate
        const u128 p3 = rnd_prime(g, 16);
        d1[5] = p3 * p3 * rnd_prime(g, 16);   // square * prime
        verify_batch(d1, &p_brho);
        factor_plans p_becm = factor_defaults();
        p_becm.batch_rho_bits = 0, p_becm.stage2 = ecm_stage2::pairs210;
        verify_batch(d1, &p_becm);
        std::vector<u128> d2(19);
        for (size_t i = 0; i < d2.size(); ++i)
            d2[i] = rnd_prime(g, 35 + unsigned(i % 15)) * rnd_prime(g, 36 + unsigned(i % 14));
        verify_batch(d2, nullptr);
        p_becm.stage2 = ecm_stage2::affine210;
        verify_batch(d2, &p_becm);
    }
    CHECK(ok);
    std::printf("factor_word_gate: %u factorizations (every n to 20000, random, semiprimes 22..104 bits, prime powers, "
                "three and four primes, smooth, Carmichael, 2^k, primes), factor_words; %.2f s\n",
                checked, gate::seconds() - t0);
    return gate::finish("factor_word_gate");
}
