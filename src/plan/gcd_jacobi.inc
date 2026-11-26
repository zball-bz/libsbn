/* hgcd.c, hgcd_appr.c, hgcd_reduce.c, hgcd_matrix.c, hgcd_step.c, gcd_subdiv_step.c, gcd.c

   THE FUNCTIONS IN THESE FILES ARE INTERNAL WITH MUTABLE INTERFACES.  IT IS
   ONLY SAFE TO REACH THEM THROUGH DOCUMENTED INTERFACES.  IN FACT, IT IS
   ALMOST GUARANTEED THAT THEY'LL CHANGE OR DISAPPEAR IN A FUTURE GNU MP
   RELEASE.

Copyright 1991, 1993-1998, 2000-2005, 2008, 2010-2012, 2019 Free Software
Foundation, Inc.

This file is part of the GNU MP Library.

The GNU MP Library is free software; you can redistribute it and/or modify
it under the terms of either:

  * the GNU Lesser General Public License as published by the Free
    Software Foundation; either version 3 of the License, or (at your
    option) any later version.

or

  * the GNU General Public License as published by the Free Software
    Foundation; either version 2 of the License, or (at your option) any
    later version.

or both in parallel, as here.

The GNU MP Library is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received copies of the GNU General Public License and the
GNU Lesser General Public License along with the GNU MP Library.  If not,
see https://www.gnu.org/licenses/.  */

// Part of plan/gcd.cpp's translation unit (the GCD on the products: GNU MP's mpn_hgcd family through libsbn v3;
// plan/gcd.hpp, docs/design/gcd.md section 4), included there at its place in namespace sbn4::plan, after
// plan/gcd_ext.inc. The Jacobi symbol (GMP mpn_jacobi_n's structure, Moller's state as v3) on the same engine: its
// hook, quote and entries.

// ---- the Jacobi symbol (GMP mpn_jacobi_n's structure, Moller's state as v3) ----

namespace {

// GMP jacobi_hook on the outer loop: every quotient into the state; the GCD found: the symbol, 0 unless it is 1.
struct jacobi_hook {
    core::gcd::jacobi_state &s;
    int symbol = 0;
    void quotient(const limb *q, size_t qn, unsigned d) noexcept {
        if (norm(q, qn)) s(d, q[0]);
    }
    void found(const limb *g, size_t gn, int d, const limb *q, size_t qn) noexcept {
        if (q && d >= 0 && norm(q, qn)) s(unsigned(d), q[0]);
        symbol = gn == 1 && g[0] == 1 ? s.sign() : 0;
    }
};

// The pair from (a/n): the numerator's limbs and the odd denominator's; when the numerator is the shorter, its twos and
// reciprocity first, then n mod a'. The jacobi loop runs on N = the shorter's limbs.
uint64_t jacobi_extra_bytes(size_t na, size_t nn) noexcept { return na < nn ? limbs_bytes(na + 1) : 0; }

using u128_loc = unsigned __int128;

inline unsigned ctz128_loc(u128_loc x) noexcept {
    return uint64_t(x) ? unsigned(__builtin_ctzll(uint64_t(x)))
                       : (64u + unsigned(__builtin_ctzll(uint64_t(x >> 64))));
}

inline int jacobi_u128_fast(u128_loc a, u128_loc n) noexcept {
    if (n == 1) return 1;
    if (a == 0) return 0;
    int s = 1;
    {
        const unsigned tz = ctz128_loc(a);
        a >>= tz;
        if ((tz & 1u) && ((uint64_t(n) & 7ull) == 3ull || (uint64_t(n) & 7ull) == 5ull)) s = -s;
    }
    while ((a | n) >> 64) {
        if (a == 1) return s;
        if (a < n) {
            if ((uint64_t(a) & uint64_t(n) & 3ull) == 3ull) s = -s;
            const u128_loc tmp = a;
            a = n;
            n = tmp;
        }
        a -= n;
        if (a == 0) return 0;
        const unsigned tz = ctz128_loc(a);
        a >>= tz;
        if ((tz & 1u) && ((uint64_t(n) & 7ull) == 3ull || (uint64_t(n) & 7ull) == 5ull)) s = -s;
    }
    uint64_t a64 = uint64_t(a), n64 = uint64_t(n);
    while (a64 > 1) {
        if (a64 < n64) {
            if ((a64 & n64 & 3ull) == 3ull) s = -s;
            const uint64_t tmp = a64;
            a64 = n64;
            n64 = tmp;
        }
        a64 -= n64;
        if (a64 == 0) return 0;
        const unsigned tz = unsigned(__builtin_ctzll(a64));
        a64 >>= tz;
        if ((tz & 1u) && ((n64 & 7ull) == 3ull || (n64 & 7ull) == 5ull)) s = -s;
    }
    return a64 == 1 ? s : 0;
}

}  // namespace

static status quote_jacobi(size_t na, size_t nn, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                           gcd_plan &out, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    gcd_plan p;
    const status st = quote_gcd(na, nn, m, leaf, finish, mul_limits{0, lim.threads}, p, tu, dot_min, reduce_min);
    if (!st.ok()) return st;
    p.kind = uint8_t(gcd_kind::jacobi);
    p.frame_bytes += jacobi_extra_bytes(na, nn);
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status jacobi_query(size_t na, size_t nn, const mul_limits &lim, gcd_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY(jacobi);
    const bool small = sbn4::algo::max(na, nn) < gcd_hgcd_min || sbn4::algo::min(na, nn) <= 2;
    return quote_jacobi(na, nn, small ? gcd_method::small : gcd_method::hgcd,
                        gcd_default_leaf(na, nn, lim.threads), gcd_finish, lim, p, tu, gcd_dot_min,
                        gcd_reduce_min);
}

status jacobi_query_forced(size_t na, size_t nn, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                           gcd_plan &p, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    SBN4_COUNT_QUERY(jacobi);
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote_jacobi(na, nn, m, leaf, finish, lim, p, tu, dot_min, reduce_min);
}

int jacobi_execute(const gcd_plan &p, const exec &e, const limb *a, const limb *n, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    size_t na = p.na, nn = p.nb;
    SBN4_REQUIRE(a[na - 1] && n[nn - 1] && (n[0] & 1), "jacobi_execute: top limbs nonzero, n odd");
    frame_scope scope(e.stack);
    if (gcd_method(p.method) == gcd_method::small) {
        limb *work = e.stack.take<limb>(core::gcd::small_work(na, nn));
        return core::gcd::jacobi(a, na, n, nn, work);
    }
    // The pair (A over B): the numerator reduced mod n, or, for a shorter numerator, its odd part a' over... n mod a'.
    unsigned sign = 0;
    const limb *num = a, *den = n;
    size_t numn = na, denn = nn;
    if (na < nn) {
        size_t z = 0;
        while (!a[z]) ++z;
        const unsigned bits = unsigned(__builtin_ctzll(a[z]));
        limb *s = e.stack.take<limb>(na + 1);
        size_t sn = na - z;
        for (size_t j = 0; j < sn; ++j)
            s[j] = bits ? (a[z + j] >> bits) | (z + j + 1 < na ? a[z + j + 1] << (64 - bits) : 0) : a[z + j];
        sn = norm(s, sn);
        // (2/n)^(64 z + bits), then reciprocity (a'/n) = (n/a') unless both are 3 mod 4.
        if ((64 * z + bits) & 1) sign ^= unsigned(((n[0] & 7) == 3) || ((n[0] & 7) == 5));
        if (sn == 1 && s[0] == 1) return 1 - 2 * int(sign);
        sign ^= unsigned((s[0] & 3) == 3 && (n[0] & 3) == 3);
        num = n, numn = nn, den = s, denn = sn;
    }
    const size_t PN = sbn4::algo::min(p.na, p.nb);
    limb *A = e.stack.take<limb>(PN + 2), *B = e.stack.take<limb>(PN + 2);
    std::memcpy(B, den, denn * sizeof(limb));
    if (numn > denn) {
        first_remainder(e, A, num, numn, den, denn, tu);
    } else {
        std::memcpy(A, num, numn * sizeof(limb));
        std::memset(A + numn, 0, (denn - numn) * sizeof(limb));
    }
    const size_t N = denn;
    if (!norm(A, N)) return N == 1 && B[0] == 1 ? 1 - 2 * int(sign) : 0;
    core::gcd::jacobi_state state = core::gcd::jacobi_state::initial(A[0], B[0], sign);
    const mul_rule rule = rule_of(p, tu);
    const engine eng(e, rule, p.leaf, PN, true, p.dot_min, p.reduce_min);
    size_t m = N;
    while (m > p.finish) {
        if (sbn4::algo::min(norm(A, m), norm(B, m)) <= 2) break;
        const size_t pl = m / 2;
        const unsigned k = eng.outer_depth(m, pl);
        size_t nn2;
        {
            frame_scope body(e.stack);
            matrix M = new_matrix(e, matrix_limbs(eng.lv[k + 1].n));
            nn2 = eng.reduce(A, B, m, pl, M, k, jacobi_observer{&state});
            if (nn2) m = nn2;
        }
        if (!nn2) {
            jacobi_hook hook{state};
            const size_t r = eng.subdiv(A, B, m, 0, hook);
            if (!r) return hook.symbol;
            m = r;
        }
    }
    const size_t an = norm(A, m), bn = norm(B, m);
    limb *work = e.stack.take<limb>(core::gcd::small_work(an, bn));
    return core::gcd::jacobi_small(A, an, B, bn, work, state);
}

status jacobi_one(const exec &e, int &symbol, const limb *a, size_t na, bool a_negative, const limb *n, size_t nn,
                  const tuning &tu) noexcept {
    na = norm(a, na), nn = norm(n, nn);
    SBN4_REQUIRE(nn && (n[0] & 1), "jacobi: n odd");
    if (!na) {
        symbol = nn == 1 && n[0] == 1;
        return ok_status();
    }
    if (na <= 2 && nn <= 2) {
        const u128_loc au = na == 1 ? u128_loc(a[0]) : ((u128_loc(a[1]) << 64) | a[0]);
        const u128_loc nu = nn == 1 ? u128_loc(n[0]) : ((u128_loc(n[1]) << 64) | n[0]);
        int j = jacobi_u128_fast(au, nu);
        symbol = a_negative && (n[0] & 2) ? -j : j;
        return ok_status();
    }
    int j;
    if (sbn4::algo::max(na, nn) < gcd_hgcd_min || sbn4::algo::min(na, nn) <= 2) {
        limb work[2 * ((((64 * gcd_hgcd_min + 51) / 52) + 7) & ~size_t(7))];
        j = core::gcd::jacobi(a, na, n, nn, work);
    } else {
        gcd_plan p;
        const uint64_t room = e.stack.room(1);
        const status st = jacobi_query(na, nn, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
        if (!st.ok()) return st;
        j = jacobi_execute(p, e, a, n, tu);
    }
    symbol = a_negative && (n[0] & 2) ? -j : j;
    return ok_status();
}

status kronecker_one(const exec &e, int &symbol, const limb *a, size_t na, bool a_negative, const limb *n, size_t nn,
                     bool n_negative, const tuning &tu) noexcept {
    na = norm(a, na), nn = norm(n, nn);
    if (!na) a_negative = false;
    if (!nn) n_negative = false;
    if (!nn) {
        symbol = (na == 1 && a[0] == 1) ? 1 : 0;
        return ok_status();
    }
    if (!na) {
        symbol = (nn == 1 && n[0] == 1) ? 1 : 0;
        return ok_status();
    }
    int sgn = (n_negative && a_negative) ? -1 : 1;
    if (na <= 2 && nn <= 2) {
        const u128_loc au = na == 1 ? u128_loc(a[0]) : ((u128_loc(a[1]) << 64) | a[0]);
        u128_loc nu = nn == 1 ? u128_loc(n[0]) : ((u128_loc(n[1]) << 64) | n[0]);
        const unsigned tz = ctz128_loc(nu);
        if (tz) {
            if (!(uint64_t(au) & 1ull)) {
                symbol = 0;
                return ok_status();
            }
            if ((tz & 1u) && ((uint64_t(au) & 7ull) == 3ull || (uint64_t(au) & 7ull) == 5ull)) sgn = -sgn;
            nu >>= tz;
        }
        if (nu == 1) {
            symbol = sgn;
            return ok_status();
        }
        if (a_negative && (uint64_t(nu) & 2ull)) sgn = -sgn;
        symbol = sgn * jacobi_u128_fast(au, nu);
        return ok_status();
    }
    if (n[0] & 1) {
        int j = 0;
        const status st = jacobi_one(e, j, a, na, a_negative, n, nn, tu);
        if (!st.ok()) return st;
        symbol = sgn * j;
        return ok_status();
    }
    if (!(a[0] & 1)) {
        symbol = 0;
        return ok_status();
    }
    size_t zl = 0;
    while (!n[zl]) ++zl;
    const unsigned zb = unsigned(__builtin_ctzll(n[zl]));
    if ((zb & 1) && ((a[0] & 7) == 3 || (a[0] & 7) == 5)) sgn = -sgn;
    size_t sn = nn - zl;
    auto shift_into = [&](limb *dst) noexcept {
        for (size_t j = 0; j < sn; ++j)
            dst[j] = zb ? (n[zl + j] >> zb) | (zl + j + 1 < nn ? n[zl + j + 1] << (64 - zb) : 0) : n[zl + j];
        sn = norm(dst, sn);
    };
    if (sn <= 1 && (zb ? ((n[zl] >> zb) | (zl + 1 < nn ? n[zl + 1] << (64 - zb) : 0)) : n[zl]) == 1) {
        symbol = sgn;
        return ok_status();
    }
    int j = 0;
    if (sn <= gcd_hgcd_min) {
        limb buf[gcd_hgcd_min];
        shift_into(buf);
        if (sn == 1 && buf[0] == 1) {
            symbol = sgn;
            return ok_status();
        }
        const status st = jacobi_one(e, j, a, na, a_negative, buf, sn, tu);
        if (!st.ok()) return st;
    } else {
        const size_t need = limbs_bytes(sn);
        const size_t room = e.stack.room(64);
        if (room < need) {
            gcd_plan p;
            (void)jacobi_query(na, sn, mul_limits{0, e.team.t ? e.team.width : 1u}, p, tu);
            return insufficient(need + p.frame_bytes, room);
        }
        frame_scope scope(e.stack);
        limb *buf = e.stack.take<limb>(sn);
        shift_into(buf);
        const status st = jacobi_one(e, j, a, na, a_negative, buf, sn, tu);
        if (!st.ok()) return st;
    }
    symbol = sgn * j;
    return ok_status();
}
