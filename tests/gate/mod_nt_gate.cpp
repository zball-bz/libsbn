// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for Phase 1B modular arithmetic and number theory:
//   - sbn4::powmod / invmod / batch_inv / crt (api/mod.hpp)
//   - sbn4::is_prime (BPSW) / is_perfect_power (api/mod.hpp)
//   - sbn4::sqrtmod / cbrtmod / rootmod (api/mod.hpp)
//   - sbn4::cxx::Integer wrappers (gcdext, kronecker, powmod, invmod, crt, is_prime, is_perfect_power,
//     sqrtmod, cbrtmod, rootmod) including contract 02 status returns and allocation-free sbn4:: layer.
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mod.hpp"
#include "api/mul.hpp"
#include "cxx/integer.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using sbn4::Integer;
using sbn4::limb;

Integer rand_bits(gate::rng &g, size_t bits, bool force_odd = false, bool force_top = true) {
    if (bits == 0) return Integer(0);
    const size_t nl = (bits + 63) / 64;
    std::vector<limb> v(nl);
    for (size_t i = 0; i < nl; ++i) v[i] = g();
    const size_t rem = bits % 64;
    if (rem) v[nl - 1] &= (limb(1) << rem) - 1;
    if (force_top) v[(bits - 1) / 64] |= limb(1) << ((bits - 1) % 64);
    if (force_odd) v[0] |= 1;
    return Integer::from_limbs(v.data(), nl, false);
}

Integer rand_limbs(gate::rng &g, size_t nl, bool force_odd = false, bool force_top = true) {
    if (nl == 0) return Integer(0);
    return rand_bits(g, 64 * nl, force_odd, force_top);
}

Integer pow2_int(size_t k) {
    const size_t nl = k / 64 + 1;
    std::vector<limb> v(nl, 0);
    v[k / 64] = limb(1) << (k % 64);
    return Integer::from_limbs(v.data(), nl, false);
}

// Deterministic prime finder >= base satisfying (p % mod == rem)
Integer find_prime_mod(const Integer &start, uint64_t mod, uint64_t rem) {
    Integer x = start;
    if (x < 3) x = Integer(3);
    if ((x.limbs()[0] & 1) == 0) x += 1;
    if (mod > 1) {
        Integer r;
        (void)sbn4::cxx::rem(r, x, Integer(mod));
        const uint64_t cur = uint64_t(r.to_int64());
        uint64_t add_v = (rem + mod - cur) % mod;
        if (add_v & 1) add_v += mod;
        if ((mod & 1) == 0 && (cur & 1) != (rem & 1)) {
            x += 1;
            (void)sbn4::cxx::rem(r, x, Integer(mod));
            const uint64_t cur2 = uint64_t(r.to_int64());
            add_v = (rem + mod - cur2) % mod;
        }
        x += Integer(add_v);
    }
    const Integer step(mod > 1 ? ((mod & 1) ? 2 * mod : mod) : 2);
    while (!sbn4::cxx::is_prime(x)) x += step;
    return x;
}

// Deterministic prime p = r^s_min * m + 1 for BSGS root tests
Integer find_prime_power_div(uint64_t r, unsigned min_bits) {
    Integer r2 = Integer(r) * Integer(r);
    Integer m(2);
    if (min_bits > 40) {
        const size_t target_m_bits = min_bits > 130 ? min_bits - 40 : 16;
        m = pow2_int(target_m_bits);
    }
    for (uint64_t k = 0; k < 200000; k += 2) {
        Integer cand_m = m + Integer(k);
        Integer rem_r;
        (void)sbn4::cxx::rem(rem_r, cand_m, Integer(r));
        if (rem_r.is_zero()) continue;   // keep exact valuation s = 2
        Integer p = r2 * cand_m + Integer(1);
        if ((p.limbs()[0] & 1) && sbn4::cxx::is_prime(p)) return p;
    }
    return Integer(0);
}

bool test_powmod_invmod(const sbn4::exec &ex, gate::rng &g) {
    bool ok = true;

    // 1. Edge cases on api::powmod and api::invmod
    {
        limb out[4]{0xdeadbeefULL, 0x1234ULL, 0, 0};
        size_t rn = 99;
        limb a = 5, e = 3, zero = 0, one = 1;
        CHECK(sbn4::powmod(ex, out, rn, &a, 1, &e, 1, &zero, 1).c == sbn4::code::unsupported);
        CHECK(out[0] == 0xdeadbeefULL && rn == 99);
        CHECK(sbn4::powmod(ex, out, rn, &a, 1, &e, 1, &one, 1).ok() && rn == 0);
        CHECK(sbn4::powmod(ex, out, rn, &zero, 1, &zero, 1, &a, 1).ok() && rn == 1 && out[0] == 1);
        CHECK(sbn4::powmod(ex, out, rn, &zero, 1, &e, 1, &a, 1).ok() && rn == 0);

        bool inv = true;
        CHECK(sbn4::invmod(ex, out, rn, inv, &a, 1, &zero, 1).c == sbn4::code::unsupported);
        CHECK(sbn4::invmod(ex, out, rn, inv, &a, 1, &one, 1).ok() && inv && rn == 0);
        limb six = 6, four = 4;
        CHECK(sbn4::invmod(ex, out, rn, inv, &four, 1, &six, 1).ok() && !inv && rn == 0);
        limb seven = 7;
        CHECK(sbn4::invmod(ex, out, rn, inv, &a, 1, &seven, 1).ok() && inv && rn == 1 && out[0] == 3);
    }

    // 2. Insufficient frame guard: empty frame leaves outputs untouched on large modulus
    {
        sbn4::frame empty;
        const sbn4::exec empty_ex{empty, {}};
        std::vector<limb> m(20, 0x7777ULL);
        m[0] |= 1, m[19] |= 1;
        std::vector<limb> a(20, 3), ev(20, 5), r(20, 0xaaaaULL);
        size_t rn = 77;
        const sbn4::status st = sbn4::powmod(empty_ex, r.data(), rn, a.data(), a.size(), ev.data(), ev.size(), m.data(), m.size());
        CHECK(st.c == sbn4::code::insufficient && st.about == sbn4::subject::memory_bytes && st.needed > 0);
        CHECK(r[0] == 0xaaaaULL && rn == 77);
    }

    // 3. Multi-limb sizes exercising mont64 (1), core::mont (2..16), big_mont mullo+mul (17..64),
    //    and big_mont PQ16 stored-spectrum REDC (400, 512), both odd, even, and power-of-2 moduli
    const size_t sizes[] = {1, 2, 8, 16, 17, 32, 64, 400, 512};
    for (size_t nl : sizes) {
        if (gate::asan && nl > 400) continue;
        for (int kind = 0; kind < 3; ++kind) {   // 0: odd, 1: even general, 2: power-of-2
            if (nl >= 400 && kind == 2) continue;
            Integer m = (kind == 2) ? pow2_int(64 * nl - 3) : rand_limbs(g, nl, kind == 0, true);
            if (kind == 1) m -= Integer(m.limbs()[0] & 1);   // force even general (not pure power of 2 via random low bits)
            if (kind == 1 && (m.limbs()[0] & 3) == 0) m += Integer(2);

            const Integer a = rand_limbs(g, nl + (g() % 2), false, true);
            const Integer b = rand_limbs(g, nl, false, true);
            const size_t e_bits = nl >= 400 ? 96 : (nl * 32 + 17);
            const Integer e1 = rand_bits(g, e_bits, false, true);
            const Integer e2 = rand_bits(g, e_bits, false, true);

            Integer p1, p2, pe, pa, pb, prod_base, pprod;
            const auto check_pow = [&](const Integer &bs, const Integer &ep, Integer &out) {
                std::vector<limb> buf(std::max<size_t>(m.size(), 1), 0);
                size_t rn = 0;
                if (nl <= 16 && !bs.negative()) {
                    gate::watched([&] {
                        ok = ok && sbn4::powmod(ex, buf.data(), rn, bs.limbs(), bs.size(), ep.limbs(), ep.size(), m.limbs(), m.size()).ok();
                    }, "sbn4::powmod");
                    out = Integer::from_limbs(buf.data(), rn, false);
                } else {
                    ok = ok && sbn4::powmod(ex, buf.data(), rn, bs.limbs(), bs.size(), ep.limbs(), ep.size(), m.limbs(), m.size()).ok();
                    out = Integer::from_limbs(buf.data(), rn, false);
                }
            };

            check_pow(a, e1, p1);
            check_pow(a, e2, p2);
            check_pow(a, e1 + e2, pe);
            CHECK(((p1 * p2) % m) == pe);   // a^e1 * a^e2 == a^(e1 + e2) mod m

            check_pow(b, e1, pb);
            check_pow((a * b) % m, e1, pprod);
            CHECK(((p1 * pb) % m) == pprod);   // (a*b)^e1 == a^e1 * b^e1 mod m

            // invmod check on invertible a (make odd and force coprime via gcd check)
            Integer a_cop = (a.is_zero() || (a.limbs()[0] & 1) == 0) ? (a + Integer(1)) : a;
            Integer gg;
            sbn4::cxx::gcd(gg, a_cop, m);
            if (gg == Integer(1)) {
                std::vector<limb> inv_buf(m.size(), 0);
                size_t rn = 0;
                bool inv = false;
                ok = ok && sbn4::invmod(ex, inv_buf.data(), rn, inv, a_cop.limbs(), a_cop.size(), m.limbs(), m.size()).ok();
                CHECK(inv);
                const Integer inv_int = Integer::from_limbs(inv_buf.data(), rn, false);
                CHECK(inv_int > Integer(0) && inv_int < m);
                CHECK(((a_cop * inv_int) % m) == Integer(1));
            }
        }
    }

    // Power-of-2 explicit invmod verification at 2048 bits
    {
        const Integer m = pow2_int(2048);
        const Integer a = rand_bits(g, 2000, true, true);
        Integer inv;
        bool inv_ok = false;
        CHECK(sbn4::cxx::invmod(inv, inv_ok, a, m).ok() && inv_ok);
        CHECK(((a * inv) % m) == Integer(1));
        CHECK(sbn4::cxx::invmod(inv, inv_ok, a * Integer(2), m).ok() && !inv_ok);
    }

    // Targeted edge cases for powmod (n = 2 with lz = 63, lz = 0, a0 = 0/1) and invmod (n = 2..130, neg/pos sx, na <> nm)
    {
        const Integer mods2[] = {
            pow2_int(64) + Integer(1),
            pow2_int(64) + Integer(3),
            pow2_int(127) + Integer(1),
            pow2_int(128) - Integer(1),
        };
        for (const Integer &m2 : mods2) {
            const Integer e1 = rand_bits(g, 95, false, true);
            const Integer e2 = rand_bits(g, 190, false, true);
            const Integer a2 = rand_bits(g, 100, false, true) % m2;
            Integer p1, p2, pe;
            CHECK(sbn4::cxx::powmod(p1, a2, e1, m2).ok());
            CHECK(sbn4::cxx::powmod(p2, a2, e2, m2).ok());
            CHECK(sbn4::cxx::powmod(pe, a2, e1 + e2, m2).ok());
            CHECK(((p1 * p2) % m2) == pe);

            Integer inv;
            bool inv_ok = false;
            CHECK(sbn4::cxx::invmod(inv, inv_ok, a2, m2).ok());
            Integer gg;
            sbn4::cxx::gcd(gg, a2, m2);
            CHECK(inv_ok == (gg == Integer(1)));
            if (inv_ok) CHECK(((a2 * inv) % m2) == Integer(1));
        }
        // Check non-invertible n = 2 odd modulus and n in {3, 24, 32, 48, 112, 113, 130} with na < nm, na == nm, na > nm
        {
            const Integer p = find_prime_mod(rand_bits(g, 63, true, true), 1, 0);
            const Integer q = find_prime_mod(rand_bits(g, 63, true, true), 1, 0);
            const Integer m2 = p * q;
            Integer inv(77);
            bool inv_ok = true;
            CHECK(sbn4::cxx::invmod(inv, inv_ok, p * Integer(3), m2).ok() && !inv_ok);
        }
        for (size_t nm_chk : {size_t(3), size_t(24), size_t(32), size_t(48), size_t(112), size_t(113), size_t(130)}) {
            const Integer m = rand_limbs(g, nm_chk, true, true);
            for (size_t na_chk : {size_t(1), nm_chk, nm_chk + 3}) {
                for (int rep = 0; rep < 3; ++rep) {
                    Integer a = rand_limbs(g, na_chk, true, true);
                    Integer gg;
                    sbn4::cxx::gcd(gg, a, m);
                    if (gg > Integer(1)) a += Integer(1);
                    sbn4::cxx::gcd(gg, a, m);
                    if (gg != Integer(1)) continue;
                    std::vector<limb> rbuf(nm_chk, 0);
                    size_t rn = 0;
                    bool inv_ok = false;
                    gate::watched([&] {
                        ok = ok && sbn4::invmod(ex, rbuf.data(), rn, inv_ok, a.limbs(), a.size(), m.limbs(), m.size()).ok();
                    }, "sbn4::invmod");
                    CHECK(inv_ok);
                    const Integer ri = Integer::from_limbs(rbuf.data(), rn, false);
                    CHECK(((a * ri) % m) == Integer(1));
                }
            }
        }
    }

    return ok;
}

bool test_batch_inv(const sbn4::exec &ex, gate::rng &g) {
    bool ok = true;
    const size_t counts[] = {0, 1, 2, 16, 64};
    const size_t nms[] = {1, 4, 16, 17, 32, 400};
    for (size_t nm : nms) {
        if (gate::asan && nm >= 400) continue;
        for (int parity = 0; parity < 2; ++parity) {
            if (nm == 400 && parity == 1) continue;   // 400-limb even tested at smaller nm; keep fast < 5s
            const Integer m = rand_limbs(g, nm, parity == 0, true);
            for (size_t cnt : counts) {
                if (nm >= 32 && cnt > 16) continue;
                std::vector<limb> in(cnt * nm, 0), out(cnt * nm, 0);
                for (size_t i = 0; i < cnt; ++i) {
                    Integer x;
                    for (;;) {
                        x = rand_limbs(g, nm, false, false) % m;
                        if (x.is_zero()) continue;
                        Integer gg;
                        sbn4::cxx::gcd(gg, x, m);
                        if (gg == Integer(1)) break;
                    }
                    std::memcpy(&in[i * nm], x.limbs(), x.size() * sizeof(limb));
                }

                bool all_inv = false;
                size_t bad = 9999;
                CHECK(sbn4::batch_inv(ex, out.data(), in.data(), cnt, m.limbs(), nm, all_inv, bad).ok());
                CHECK(all_inv && bad == cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    const Integer xi = Integer::from_limbs(&in[i * nm], nm, false);
                    const Integer oi = Integer::from_limbs(&out[i * nm], nm, false);
                    CHECK(((xi * oi) % m) == Integer(1));
                }

                // In-place aliasing check: out == in
                if (cnt > 0) {
                    std::vector<limb> alias = in;
                    CHECK(sbn4::batch_inv(ex, alias.data(), alias.data(), cnt, m.limbs(), nm, all_inv, bad).ok());
                    CHECK(all_inv && alias == out);
                }
            }
        }
    }

    // Injected non-invertible failure index + factor extraction
    {
        const Integer p = find_prime_mod(rand_bits(g, 256, true, true), 1, 0);
        const Integer q = find_prime_mod(rand_bits(g, 256, true, true), 1, 0);
        const Integer m = p * q;
        const size_t nm = m.size();
        const size_t cnt = 8;
        std::vector<limb> in(cnt * nm, 0), out(cnt * nm, 0x55ULL), fac(nm, 0);
        for (size_t i = 0; i < cnt; ++i) {
            Integer x = (i == 5) ? (p * Integer(3)) : (rand_bits(g, 200, true, true) * Integer(2) + Integer(1));
            if (i != 5) {
                Integer gg;
                for (;;) {
                    sbn4::cxx::gcd(gg, x, m);
                    if (gg == Integer(1)) break;
                    x += Integer(1);
                }
            }
            x = x % m;
            std::memcpy(&in[i * nm], x.limbs(), x.size() * sizeof(limb));
        }
        bool all_inv = true;
        size_t bad = 0;
        size_t fn = 0;
        CHECK(sbn4::batch_inv(ex, out.data(), in.data(), cnt, m.limbs(), nm, all_inv, bad, fac.data(), &fn).ok());
        CHECK(!all_inv && bad == 5);
        CHECK(Integer::from_limbs(fac.data(), fn, false) == p);
        CHECK(out[0] == 0x55ULL);   // out untouched
    }

    return ok;
}

bool test_crt(const sbn4::exec &ex, gate::rng &g) {
    bool ok = true;
    const size_t sizes[] = {1, 2, 16, 17, 120, 400};
    for (size_t nl : sizes) {
        if (gate::asan && nl >= 400) continue;
        // Coprime test
        const Integer m = rand_limbs(g, nl, true, true);
        Integer n = rand_limbs(g, nl, false, true);
        for (;;) {
            Integer gg;
            sbn4::cxx::gcd(gg, m, n);
            if (gg == Integer(1)) break;
            n += Integer(1);
        }
        const Integer a = rand_limbs(g, nl + 1, false, false);
        const Integer b = rand_limbs(g, nl + 1, false, false);
        const bool an = (g() & 1) != 0, bn = (g() & 1) != 0;
        std::vector<limb> r(m.size() + n.size() + 2, 0), M(m.size() + n.size() + 2, 0);
        size_t rn = 0, Mn = 0;
        bool sol = false;
        CHECK(sbn4::crt(ex, r.data(), rn, M.data(), &Mn, sol, a.limbs(), a.size(), an, m.limbs(), m.size(), b.limbs(),
                        b.size(), bn, n.limbs(), n.size())
                  .ok());
        CHECK(sol);
        const Integer rx = Integer::from_limbs(r.data(), rn, false);
        const Integer Mx = Integer::from_limbs(M.data(), Mn, false);
        CHECK(Mx == m * n);
        CHECK(rx < Mx);
        const Integer as = an ? -a : a;
        const Integer bs = bn ? -b : b;
        CHECK(((rx - as) % m) == Integer(0));
        CHECK(((rx - bs) % n) == Integer(0));

        // Non-coprime solvable and unsolvable
        const Integer d(15);
        const Integer mc = m * d, nc = n * d;
        const Integer x_true = rand_limbs(g, nl, false, false);
        Integer ra, rb;
        (void)sbn4::cxx::rem(ra, x_true, mc);
        (void)sbn4::cxx::rem(rb, x_true, nc);
        Integer c_r, c_M;
        bool c_sol = false;
        CHECK(sbn4::cxx::crt(c_r, &c_M, c_sol, ra, mc, rb, nc).ok());
        CHECK(c_sol && c_M == m * n * d && c_r < c_M);
        CHECK(((c_r - ra) % mc) == Integer(0) && ((c_r - rb) % nc) == Integer(0));

        CHECK(sbn4::cxx::crt(c_r, &c_M, c_sol, ra, mc, rb + Integer(1), nc).ok());
        CHECK(!c_sol);
    }
    return ok;
}

bool test_is_prime_and_pp(const sbn4::exec &ex, gate::rng &g) {
    bool ok = true;

    // Small edges & < 2^104 handover
    CHECK(!sbn4::cxx::is_prime(Integer(0)) && !sbn4::cxx::is_prime(Integer(1)));
    CHECK(!sbn4::cxx::is_prime(Integer(-7)) && sbn4::cxx::is_prime(Integer(2)) && sbn4::cxx::is_prime(Integer(3)));
    CHECK(!sbn4::cxx::is_prime(Integer(4)) && !sbn4::cxx::is_prime(Integer(561)));
    // Mersenne primes M89 = 2^89 - 1, M107 = 2^107 - 1, M127 = 2^127 - 1, M521 = 2^521 - 1
    CHECK(sbn4::cxx::is_prime(pow2_int(89) - Integer(1)));
    CHECK(sbn4::cxx::is_prime(pow2_int(107) - Integer(1)));
    CHECK(sbn4::cxx::is_prime(pow2_int(127) - Integer(1)));
    CHECK(sbn4::cxx::is_prime(pow2_int(521) - Integer(1)));

    // Known > 2^104 Carmichael number: (6k+1)(12k+1)(18k+1) for k = 10000000000000? Construct from p1, p2, p3 where all prime!
    // Search small k >= 10^11? Wait: for Chernick's Carmichael construction: U_3(k) = (6k+1)(12k+1)(18k+1).
    for (uint64_t k = 100000000000ULL;; ++k) {
        const Integer p1(6 * k + 1), p2(12 * k + 1), p3(18 * k + 1);
        if (sbn4::cxx::is_prime(p1) && sbn4::cxx::is_prime(p2) && sbn4::cxx::is_prime(p3)) {
            const Integer carm = p1 * p2 * p3;
            sbn4::proof how = sbn4::proof::probable;
            CHECK(!sbn4::cxx::is_prime(carm, &how) && how == sbn4::proof::proven);
            break;
        }
    }

    // Semiprimes, prime squares, and primes at 128, 256, 512, 1024, 1536, 2048 bits
    const size_t bits_list[] = {128, 256, 512, 1024, 1536, 2048};
    for (size_t bits : bits_list) {
        if (gate::asan && bits >= 1536) continue;
        const Integer p = find_prime_mod(rand_bits(g, bits, true, true), 1, 0);
        sbn4::proof how = sbn4::proof::proven;
        CHECK(sbn4::cxx::is_prime(p, &how) && how == sbn4::proof::probable);
        CHECK(!sbn4::cxx::is_prime(p * p, &how) && how == sbn4::proof::proven);
        const Integer q = find_prime_mod(rand_bits(g, bits / 2, true, true), 1, 0);
        CHECK(!sbn4::cxx::is_prime(p * q, &how) && how == sbn4::proof::proven);
    }

    // Perfect powers: 0, 1, pure 2^k, odd/even b^k, maximal k canonicalization, smooth non-powers, negative powers
    {
        Integer b;
        uint64_t e = 0;
        CHECK(!sbn4::cxx::is_perfect_power(Integer(0), &b, &e));
        CHECK(!sbn4::cxx::is_perfect_power(Integer(1), &b, &e));
        CHECK(!sbn4::cxx::is_perfect_power(Integer(-1), &b, &e));
        CHECK(!sbn4::cxx::is_perfect_power(Integer(-16), &b, &e));
        CHECK(sbn4::cxx::is_perfect_power(Integer(-8), &b, &e) && b == Integer(-2) && e == 3);
        CHECK(sbn4::cxx::is_perfect_power(Integer(-64), &b, &e) && b == Integer(-4) && e == 3);
        CHECK(sbn4::cxx::is_perfect_power(Integer(64), &b, &e) && b == Integer(2) && e == 6);
        CHECK(!sbn4::cxx::is_perfect_power(Integer(72)));

        // 2^k up to 2^300
        for (size_t k : {size_t(2), size_t(3), size_t(64), size_t(127), size_t(300)}) {
            CHECK(sbn4::cxx::is_perfect_power(pow2_int(k), &b, &e) && b == Integer(2) && e == k);
            if (k == 3) CHECK(sbn4::cxx::is_perfect_power(pow2_int(k) + Integer(1), &b, &e) && b == Integer(3) && e == 2);
            else CHECK(!sbn4::cxx::is_perfect_power(pow2_int(k) + Integer(1)));
            if (k > 2) CHECK(!sbn4::cxx::is_perfect_power(pow2_int(k) - Integer(1)));
        }

        // Large bases and large exponents (both with and without small prime factors)
        auto pow_int = [](const Integer &x, uint64_t k) {
            Integer res(1), pw(x);
            for (; k; k >>= 1, pw = pw * pw)
                if (k & 1) res = res * pw;
            return res;
        };
        const Integer base1 = find_prime_mod(rand_bits(g, 90, true, true), 1, 0);
        const Integer base2 = find_prime_mod(rand_bits(g, 200, true, true), 1, 0);
        const Integer base3 = Integer(6) * base1;   // has factors 2 and 3
        const std::pair<Integer, uint64_t> cases[] = {
            {base1, 2}, {base1, 3}, {base1, 4}, {base1, 5}, {base1, 6}, {base1, 7},
            {base1, 13}, {base1, 17}, {base2, 3}, {base2, 5}, {base2, 9},
            {base3, 6}, {base3, 12},
            {Integer(101), 31},
        };
        for (const auto &[bs, kp] : cases) {
            const Integer v = pow_int(bs, kp);
            CHECK(sbn4::cxx::is_perfect_power(v, &b, &e) && b == bs && e == kp);
            CHECK(!sbn4::cxx::is_perfect_power(v + Integer(1)));
            CHECK(!sbn4::cxx::is_perfect_power(v - Integer(1)));
            // Also check api::is_perfect_power zero-heap on region exec
            std::vector<limb> b_buf((v.size() + 1) / 2 + 1, 0);
            size_t bn = 0;
            uint64_t ke = 0;
            bool pp = false;
            CHECK(sbn4::is_perfect_power(ex, pp, b_buf.data(), &bn, &ke, v.limbs(), v.size()).ok());
            CHECK(pp && ke == kp && Integer::from_limbs(b_buf.data(), bn, false) == bs);
        }
    }

    return ok;
}

bool test_roots(const sbn4::exec &ex, gate::rng &g) {
    bool ok = true;

    // 1. Multi-limb primes covering p % 4 == 3, p % 8 == 5, p % 8 == 1 (Tonelli-Shanks & Cipolla s > 24),
    //    p % 3 == 2, p % 9 == 4, p % 9 == 7, p % 9 == 1
    std::vector<Integer> primes;
    const size_t widths[] = {128, 256, 1100};   // 1100 bits hits big_mont > 16 limbs!
    for (size_t bits : widths) {
        if (gate::asan && bits >= 1100) continue;
        primes.push_back(find_prime_mod(rand_bits(g, bits, true, true), 4, 3));
        primes.push_back(find_prime_mod(rand_bits(g, bits, true, true), 8, 5));
        primes.push_back(find_prime_mod(rand_bits(g, bits, true, true), 72, 1));    // 1 mod 8 AND 1 mod 9 (Tonelli + AMM 3)
        primes.push_back(find_prime_mod(rand_bits(g, bits, true, true), 72, 25));   // 1 mod 8 AND 7 mod 9
        primes.push_back(find_prime_mod(rand_bits(g, bits, true, true), 9, 4));     // 4 mod 9
        primes.push_back(find_prime_mod(rand_bits(g, bits, true, true), 3, 2));     // 2 mod 3
    }
    // Proth primes triggering Cipolla (s > 24): k * 2^60 + 1 and k * 2^128 + 1
    primes.push_back(find_prime_mod(pow2_int(140) + Integer(1), 1ULL << 30, 1));
    // Giant > 16-limb Proth prime with s >= 128
    if (!gate::asan) {
        Integer k(3);
        const Integer pow128 = pow2_int(128);
        const Integer pow960 = pow2_int(960);
        for (;;) {
            Integer cand = k * pow960 * pow128 + Integer(1);
            if (sbn4::cxx::is_prime(cand)) {
                primes.push_back(cand);
                break;
            }
            k += Integer(2);
        }
    }

    for (const Integer &p : primes) {
        Integer r, chk;
        bool ex_flag = false;

        // a == 0
        CHECK(sbn4::cxx::sqrtmod(r, ex_flag, Integer(0), p).ok() && ex_flag && r.is_zero());
        CHECK(sbn4::cxx::cbrtmod(r, ex_flag, Integer(0), p).ok() && ex_flag && r.is_zero());
        CHECK(sbn4::cxx::rootmod(r, ex_flag, Integer(0), 7, p).ok() && ex_flag && r.is_zero());

        for (int rep = 0; rep < 3; ++rep) {
            const Integer x = rand_bits(g, 100, false, true) % p;
            const Integer sq = (x * x) % p;
            CHECK(sbn4::cxx::sqrtmod(r, ex_flag, sq, p).ok() && ex_flag);
            CHECK(((r * r) % p) == sq);

            const Integer cb = (sq * x) % p;
            CHECK(sbn4::cxx::cbrtmod(r, ex_flag, cb, p).ok() && ex_flag);
            CHECK((((r * r) % p) * r) % p == cb);

            for (uint64_t k : {uint64_t(1), uint64_t(5), uint64_t(6), uint64_t(12)}) {
                Integer ak;
                CHECK(sbn4::cxx::powmod(ak, x, Integer(k), p).ok());
                CHECK(sbn4::cxx::rootmod(r, ex_flag, ak, k, p).ok() && ex_flag);
                CHECK(sbn4::cxx::powmod(chk, r, Integer(k), p).ok() && chk == ak);
            }
        }

        // Quadratic non-residue
        for (uint64_t c = 2; c < 64; ++c) {
            if (sbn4::cxx::kronecker(Integer(c), p) == -1) {
                Integer before(42);
                CHECK(sbn4::cxx::sqrtmod(before, ex_flag, Integer(c), p).ok() && !ex_flag);
                CHECK(before == Integer(42));
                CHECK(sbn4::cxx::sqrtmod(before, ex_flag, Integer(c) - p, p).ok() && !ex_flag);
                break;
            }
        }

        // Cubic non-residue when p % 3 == 1
        Integer pm1_rem;
        (void)sbn4::cxx::rem(pm1_rem, p, Integer(3));
        if (pm1_rem == Integer(1)) {
            const Integer e3 = (p - Integer(1)) / Integer(3);
            for (uint64_t c = 2; c < 64; ++c) {
                Integer test_c;
                CHECK(sbn4::cxx::powmod(test_c, Integer(c), e3, p).ok());
                if (test_c != Integer(1)) {
                    Integer before(99);
                    CHECK(sbn4::cxx::cbrtmod(before, ex_flag, Integer(c), p).ok() && !ex_flag);
                    CHECK(before == Integer(99));
                    break;
                }
            }
        }
    }

    // 2. Multi-limb AMM + BSGS with r = 5, 7, 101, 1009 (r^2 | p - 1) and unsupported r = 1000003
    for (uint64_t r_prime : {uint64_t(5), uint64_t(7), uint64_t(101), uint64_t(1009)}) {
        const Integer p = find_prime_power_div(r_prime, 150);
        CHECK(p > Integer(0));
        const Integer x = rand_bits(g, 120, false, true) % p;
        Integer ak, root, chk;
        bool ex_flag = false;
        CHECK(sbn4::cxx::powmod(ak, x, Integer(r_prime), p).ok());
        CHECK(sbn4::cxx::rootmod(root, ex_flag, ak, r_prime, p).ok() && ex_flag);
        CHECK(sbn4::cxx::powmod(chk, root, Integer(r_prime), p).ok() && chk == ak);

        // Non-residue check
        const Integer e_nr = (p - Integer(1)) / Integer(r_prime);
        for (uint64_t c = 2; c < 128; ++c) {
            Integer pw;
            CHECK(sbn4::cxx::powmod(pw, Integer(c), e_nr, p).ok());
            if (pw != Integer(1)) {
                CHECK(sbn4::cxx::rootmod(root, ex_flag, Integer(c), r_prime, p).ok() && !ex_flag);
                break;
            }
        }
    }
    {
        const Integer p = find_prime_power_div(1000003ull, 80);
        CHECK(p > Integer(0));
        Integer ak, root(77);
        CHECK(sbn4::cxx::powmod(ak, Integer(7), Integer(1000003ull), p).ok());
        bool ex_flag = true;
        const sbn4::status st = sbn4::cxx::rootmod(root, ex_flag, ak, 1000003ull, p);
        CHECK(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit);
        CHECK(root == Integer(77));
    }

    // 3. Domain errors in api and cxx (even p > 2, p < 2, k == 0) + negative inputs in cxx
    {
        Integer r(123);
        bool ex_flag = true;
        CHECK(sbn4::cxx::sqrtmod(r, ex_flag, Integer(1), Integer(1)).c == sbn4::code::unsupported);
        CHECK(sbn4::cxx::sqrtmod(r, ex_flag, Integer(1), Integer(10)).c == sbn4::code::unsupported);
        CHECK(sbn4::cxx::cbrtmod(r, ex_flag, Integer(1), Integer(10)).c == sbn4::code::unsupported);
        CHECK(sbn4::cxx::rootmod(r, ex_flag, Integer(1), 0, Integer(7)).c == sbn4::code::unsupported);
        CHECK(r == Integer(123));

        // Negative powmod, invmod, and base
        CHECK(sbn4::cxx::powmod(r, Integer(-5), Integer(3), Integer(13)).ok() && r == Integer(5));
        CHECK(sbn4::cxx::powmod(r, Integer(3), Integer(-2), Integer(11)).ok() && r == Integer(5));   // 3^-2 mod 11 = 4^2 = 5
        CHECK(sbn4::cxx::powmod(r, Integer(2), Integer(-1), Integer(6)).c == sbn4::code::unsupported);
        bool inv = false;
        CHECK(sbn4::cxx::invmod(r, inv, Integer(-3), Integer(11)).ok() && inv && r == Integer(7));

        // gcdext & kronecker on cxx::Integer
        Integer g_out, x_out, y_out;
        const Integer A = -rand_bits(g, 300, false, true);
        const Integer B = rand_bits(g, 280, false, true);
        sbn4::cxx::gcdext(g_out, &x_out, &y_out, A, B);
        CHECK(x_out * A + y_out * B == g_out && g_out >= Integer(1));
        CHECK(sbn4::cxx::kronecker(A, Integer(0)) == 0);
        CHECK(sbn4::cxx::kronecker(Integer(-1), Integer(-1)) == -1);
    }

    (void)ex;
    return ok;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region reg;
    sbn4::region_options opt{};
    opt.bytes = 64ull << 20;
    CHECK(reg.create(opt).ok());
    const sbn4::exec &ex = reg.exec();
    gate::rng g(0x51a1b07c'992103aaULL);

    CHECK(test_powmod_invmod(ex, g));
    CHECK(test_batch_inv(ex, g));
    CHECK(test_crt(ex, g));
    CHECK(test_is_prime_and_pp(ex, g));
    CHECK(test_roots(ex, g));

    std::printf("mod_nt_gate: powmod/invmod/batch_inv/crt/is_prime/is_perfect_power/roots; %.2f s\n",
                gate::seconds() - t0);
    return gate::finish("mod_nt_gate");
}
