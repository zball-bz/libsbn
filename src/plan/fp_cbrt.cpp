// SPDX-License-Identifier: LGPL-3.0-or-later
// fp cbrt above the S kernel (docs/proofs/fp-cbrt.md section 7): Newton on the root on fp mul and div's routes
// (plan/fp_mul.cpp, plan/fp_km.cpp); the shared quotes: plan/fp_parts.hpp.
#include "common/algo.hpp"
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

// ---- cbrt above the S kernel (docs/proofs/fp-cbrt.md section 7): Newton on the root, c' = c + (x - c^3) / (3 c^2) ----

namespace {

// The levels: ns[L] = k, ns[j-1] = floor((ns[j] + 4) / 2) (2 ns[j-1] >= ns[j] + 3), ns[0] <= cbrt_max_limbs (the S
// kernel's root); L >= 1 above it.
int cbrt_ladder(int64_t k, int64_t *ns) noexcept {
    int64_t t[64];
    int L = 0;
    t[0] = k;
    while (t[L] > core::fp::cbrt_max_limbs) {
        t[L + 1] = (t[L] + 4) / 2;
        ++L;
    }
    for (int i = 0; i <= L; ++i) ns[i] = t[L - i];
    return L;
}

// Its buffers in limbs, each one take, the largest level's: C (two: the levels below the top; the top's root is z),
// Q2 = c^2 (2n), Q3 = c^2 c (the full shape of n' + 3 by n: c short), R = |x| - Q3 (n' + 5; later the sum c +- d),
// D = |r| / c^2 (n' - n + 5).
struct cbrt_bufs {
    int64_t c, q2, q3, r, d;
};
cbrt_bufs cbrt_sizes(const int64_t *ns, int L) noexcept {
    cbrt_bufs s{ns[L - 1], 0, 0, 0, 0};
    for (int j = 1; j <= L; ++j) {
        const int64_t n = ns[j - 1], np = ns[j];
        s.q2 = sbn4::algo::max(s.q2, 2 * n);
        s.q3 = sbn4::algo::max(s.q3, n + np + 3);
        s.r = sbn4::algo::max(s.r, np + 5);
        s.d = sbn4::algo::max(s.d, np - n + 5);
    }
    return s;
}
uint64_t cbrt_own_bytes(const cbrt_bufs &s) noexcept {
    return 2 * take_bytes(uint64_t(s.c) * 8) + take_bytes(uint64_t(s.q2) * 8) + take_bytes(uint64_t(s.q3) * 8) +
           take_bytes(uint64_t(s.r) * 8) + take_bytes(uint64_t(s.d) * 8);
}
// The levels' products on what the buffers leave (docs/proofs/fp-cbrt.md section 7): c^2 exact, the top n' + 3 limbs of
// c^2 c, |r| / c^2 at n' - n + 5 limbs. c^2 has 2n limbs, or 2n - 1 where its top limb is zero (c's top limb below
// 2^32): the product's window (n' + 3, or n' + 2 for odd n') and the divisor's length follow it, so both shapes are
// quoted (2026-11-07: at k = 96785 the shorter one crossed a product route and needed more than the longer's quote).
status cbrt_quote(const int64_t *ns, int L, const mul_limits &rest, uint64_t &bytes, const tuning &tu) noexcept {
    quotes q;
    for (int j = 1; j <= L && !q.hard; ++j) {
        const int64_t n = ns[j - 1], np = ns[j];
        fp_plan a{};
        q.add(fp_mul_query(fp::mulshape{2 * n + 1, n, n, true}, true, rest, a, tu), a.frame_bytes);
        for (const int64_t m2 : {2 * n, 2 * n - 1}) {
            fp_plan b{}, c{};
            if (m2 == 2 * n || m2 < np + 3)   // (even n': both windows n' + 3, one query; contract 05 "一次规划")
                q.add(fp_mul_query(fp::mulshape{np + 3, sbn4::algo::min(m2, np + 3), n, true}, false, rest, b, tu), b.frame_bytes);
            q.add(fp_div_query(np - n + 5, m2, rest, c, tu), c.frame_bytes);
        }
    }
    bytes = q.bytes;
    return q.st;
}

status cbrt_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    int64_t ns[64];
    const int L = cbrt_ladder(k, ns);
    const cbrt_bufs sz = cbrt_sizes(ns, L);
    if (e.stack.room(1) < cbrt_own_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *C[2] = {opt_take(e.stack, sz.c), opt_take(e.stack, sz.c)};
    limb *Q2 = opt_take(e.stack, sz.q2), *Q3 = opt_take(e.stack, sz.q3), *R = opt_take(e.stack, sz.r);
    limb *D = opt_take(e.stack, sz.d);
    const uint64_t sign = x.ns & fp::sign_bit;
    const int64_t ec = x.e + 2 >= 0 ? (x.e + 2) / 3 : -((-(x.e + 2) + 2) / 3);   // ceil(e / 3): the root's top
    // The levels run on |x| B^(-3 (ec - 1)) (its exponent 1 .. 3, its root's top es = 1; the root scales exactly, the
    // result takes ec back): at the true scale c^2 c's grid sits near x.e - k, and for x.e near -2^55 its leps would leave
    // contract 04's range (2026-11-07, the exponent edges; checked builds stopped fp mul's precondition).
    constexpr int64_t es = 1;
    const fx ax{x.d, x.e - 3 * (ec - es), x.ns & ~fp::sign_bit};
    // level 0: the S kernel's root at ns[0] limbs on grid es - ns[0], within 4 units
    (void)sbn4_fp_cbrt(C[0], &ax, 64 * (es - ns[0]) + 2);
    for (int j = 1; j <= L; ++j) {
        const int64_t n = ns[j - 1], np = ns[j], Gp = es - np;
        const fx c{C[(j - 1) & 1], es, uint64_t(n)};
        limb *T = j == L ? z : C[j & 1];
        // q2 = c^2 exactly (the full shape of k = 2n + 1)
        fxr r2;
        status st = fp_sqr_call(e, r2, Q2, c, 64 * (2 * (es - n) - 1) + 2, tu);
        if (!st.ok()) return st;
        const fx q2{Q2, r2.e, r2.ns};
        // q3 = the top np + 3 limbs of q2 c (grid Lq), within 4 units of it
        const int64_t Lq = q2.e + es - (np + 3);
        fxr r3;
        st = fp_mul_call(e, r3, Q3, q2, c, 64 * Lq + 2, tu);
        if (!st.ok()) return st;
        const fx q3{Q3, r3.e, r3.ns};
        // r = |x| - q3 on grid Lq (within 2 units more)
        const fxr rr = sbn4_fp_sub(R, &ax, &q3, 64 * Lq + 1);
        fx d{D, 0, 0};
        if (fp::len(rr.ns)) {
            // d = (|r| / q2) / 3 at np - n + 5 limbs of the quotient (grid at most Gp - 1)
            const fx ar{R, rr.e, rr.ns & ~fp::sign_bit};
            const int64_t Ld = ar.e - q2.e + 1 - (np - n + 5);
            fxr rd;
            st = fp_div_call(e, rd, D, ar, q2, 64 * Ld + 2, tu);
            if (!st.ok()) return st;
            int64_t nd = fp::len(rd.ns), ed = rd.e;
            limb rem = 0;   // floor(D / 3), top down: rem B + D_i = 3 (rem M + D_i / 3) + rem + D_i mod 3, M = (B - 1) / 3
            for (int64_t i = nd - 1; i >= 0; --i) {
                const limb di = D[i], q0 = di / 3, t = rem + (di - 3 * q0), c3 = t >= 3;
                D[i] = rem * 0x5555555555555555ull + q0 + c3;
                rem = t - 3 * c3;
            }
            while (nd && !D[nd - 1]) --nd, --ed;
            d = fx{D, ed, uint64_t(nd) | (rr.ns & fp::sign_bit)};
        }
        // c' = c + d on grid Gp - 1 into R (|error| < 2 units of it), then its top limbs from Gp (floor), clamped
        // into [B^(es-1), B^es - B^Gp]
        fxr s{c.e, c.ns};
        const limb *sd = c.d;
        if (fp::len(d.ns)) {
            s = sbn4_fp_add(R, &c, &d, 64 * (Gp - 1) + 1);
            sd = R;
        }
        const int64_t nsl = fp::len(s.ns), gs = s.e - nsl;
        const bool over = s.e > es, under = !nsl || (s.ns & fp::sign_bit) || s.e < es;
        if (over) {
            for (int64_t i = 0; i < np; ++i) T[i] = ~limb(0);
        } else if (!under) {
            for (int64_t i = 0; i < np; ++i) {
                const int64_t at = Gp + i - gs;
                T[i] = at >= 0 && at < nsl ? sd[at] : 0;
            }
        }
        if (under || (!over && !T[np - 1])) {
            for (int64_t i = 0; i < np; ++i) T[i] = 0;
            T[np - 1] = 1;
        }
    }
    out = fxr{ec, uint64_t(k) | sign};
    return ok_status();
}

}  // namespace

status fp_cbrt_query(int64_t k, int64_t nx, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_cbrt, uint64_t(k), uint64_t(nx), lim.memory_bytes, lim.threads, &tu);
    fp_plan q{};
    q.k = k;
    q.kb = k > 0 ? nx : 0;
    q.threads = lim.threads ? lim.threads : 1;
    q.method = uint8_t(fp_method::s_kernel);
    if (k <= core::fp::cbrt_max_limbs) {
        p = q;
        return ok_status();
    }
    q.method = uint8_t(fp_method::newton);
    int64_t ns[64];
    const int L = cbrt_ladder(k, ns);
    const uint64_t own = cbrt_own_bytes(cbrt_sizes(ns, L));
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    uint64_t bytes = 0;
    const status r = cbrt_quote(ns, L, rest, bytes, tu);
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok()) return insufficient(own + bytes, lim.memory_bytes);
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

fxr fp_cbrt_execute(const fp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    const int64_t ec = x.e + 2 >= 0 ? (x.e + 2) / 3 : -((-(x.e + 2) + 2) / 3);
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_cbrt(z, &x, 64 * (ec - p.k) + 2);
    fxr out{};
    const status st = cbrt_run(e, out, z, x, p.k, tu);
    SBN4_INVARIANT(st.ok(), "fp cbrt: a plan's frame runs it");
    return out;
}

status fp_cbrt_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, const tuning &tu) noexcept {
    const int64_t k = fp::cbrt_need(x, leps);
    if (k <= core::fp::cbrt_max_limbs) {
        out = k > 0 ? sbn4_fp_cbrt(z, &x, leps) : fxr{0, 0};
        return ok_status();
    }
    const status st = cbrt_run(e, out, z, x, k, tu);
    if (st.ok() || st.c != code::insufficient) return st;
    fp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_cbrt_query(k, fp::len(x.ns), mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    SBN4_INVARIANT(!q.ok(), "fp cbrt: the fresh path fails only where the query does");
    return q;
}

}  // namespace sbn4::plan
