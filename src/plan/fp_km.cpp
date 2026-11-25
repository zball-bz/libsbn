// SPDX-License-Identifier: LGPL-3.0-or-later
// fp div and sqrt above the inline S range: one Karp-Markstein level (fp_method::km, km_spec; docs/proofs/fp-large.md
// §4, §5) on inv's or rsqrt's route, the query of either (km_query) and the entries of both (km_root and short_root's
// runs: plan/fp_root.cpp), and the division by a short divisor (§8). The rest: plan/fp_parts.hpp.
#include "common/algo.hpp"
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

// ---- div and sqrt above the S tier: one Karp-Markstein level (fp_method::km; docs/proofs/fp-large.md §4, §5) ----

namespace {

// y = 1/|b|, resp. 1/sqrt(x), at h limbs in Y (grid e_top - h) by the operation's route (the S kernel or the ladder);
// its stripped top limb 0, B^e_top clamped (place_seed). Fails only as the ladder does.
status inv_into(const exec &e, limb *Y, const fx &b, int64_t h, const tuning &tu) noexcept {
    const int64_t e_top = 1 - b.e;
    fxr s{};
    const fp_method m = fp_route_method(fp_route_op::inv, h, tu);
    if (h <= core::fp::div_max_limbs && m == fp_method::s_kernel) {
        s = sbn4_fp_inv(Y, &b, 64 * (e_top - h) + 2);
    } else {
        const status st = inv_run(e, s, Y, b, h, m == fp_method::s_kernel ? fp_method::newton : m, tu);
        if (!st.ok()) return st;
    }
    place_seed(Y, h, s, e_top);
    return ok_status();
}
status rsqrt_into(const exec &e, limb *Y, const fx &x, int64_t h, const tuning &tu) noexcept {
    const int64_t e_top = (2 - x.e) >> 1;
    fxr s{};
    const fp_method m = fp_route_method(fp_route_op::rsqrt, h, tu);
    if (h <= core::fp::root_max_limbs && m == fp_method::s_kernel) {
        s = sbn4_fp_rsqrt(Y, &x, 64 * (e_top - h) + 2);
    } else {
        const status st = rsqrt_run(e, s, Y, x, h, m == fp_method::s_kernel ? fp_method::newton : m, tu);
        if (!st.ok()) return st;
    }
    place_seed(Y, h, s, e_top);
    return ok_status();
}
quotes &add_inv(quotes &q, int64_t h, int64_t nb, const mul_limits &rest, const tuning &tu) noexcept {
    fp_plan p{};
    const status r = fp_inv_query(h, nb, rest, p, tu);
    q.add(r, p.frame_bytes);
    return q;
}
quotes &add_rsqrt(quotes &q, int64_t h, int64_t nx, const mul_limits &rest, const tuning &tu) noexcept {
    fp_plan p{};
    const status r = fp_rsqrt_query(h, nx, rest, p, tu);
    q.add(r, p.frame_bytes);
    return q;
}

// r = (a limbs from j0, zero below a) - r mod B^len in place (a's index j0 + i at r[i]); returns the borrow out.
limb sub_from(limb *r, const limb *a, int64_t na, int64_t j0, int64_t len) noexcept {
    limb borrow = 0;
    for (int64_t i = 0; i < len; ++i) {
        const int64_t j = j0 + i;
        const limb ai = j >= 0 && j < na ? a[j] : 0, t = ai - r[i];
        const limb b1 = ai < r[i];
        r[i] = t - borrow;
        borrow = b1 | (t < borrow);
    }
    return borrow;
}

}  // namespace

namespace fp_parts {

// sub_from on e's team (a 26M-limb residual on the caller took 14 ms of a 16-rank division at 52M limbs,
// bench/runs/2026-11-03_div): the head below a (its zeros) and the tail above it on the caller, a's limbs by
// exec_rsub_on and the head's borrow carried into them (a - r and a borrow in: a borrow out of one of the two at most).
limb sub_from_on(const exec &e, limb *r, const limb *a, int64_t na, int64_t j0, int64_t len) noexcept {
    const int64_t i0 = sbn4::algo::clamp<int64_t>(-j0, 0, len), i1 = sbn4::algo::clamp<int64_t>(na - j0, i0, len);   // a: r[i0 .. i1)
    if (!e.team.t || i1 - i0 < int64_t(exec_copy_min)) return sub_from(r, a, na, j0, len);
    limb borrow = sub_from(r, a, na, j0, i0);
    const limb bm = exec_rsub_on(e, r + i0, a + (j0 + i0), size_t(i1 - i0));
    const limb b2 = borrow ? core::sub_1(r + i0, size_t(i1 - i0), 1) : 0;
    borrow = bm | b2;
    for (int64_t i = i1; i < len; ++i) {   // above a: 0 - r - borrow
        const limb t = 0 - r[i], b1 = r[i] != 0;
        r[i] = t - borrow;
        borrow = b1 | (t < borrow);
    }
    return borrow;
}

}  // namespace fp_parts

namespace fp_parts {

// km_spec (docs/proofs/fp-large.md §4.1, §5.1): y's (h limbs) stored spectrum for the two linear products y A (A: h limbs)
// and y R (R: kt limbs, each of kts), on the h x h product's route's shape (directly or folded) and ranks, else (the
// caller alone) the query's; false where none runs them (on a team: where the route is neither PQ16 nor middle NTT48).
bool km_spec_plan(int64_t h, const int64_t *kts, unsigned nkt, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    spectrum_use uses[3] = {{uint64_t(h), uint64_t(h), spectrum_mode::linear}, {}, {}};
    for (unsigned i = 0; i < nkt; ++i) uses[1 + i] = {uint64_t(kts[i]), uint64_t(h), spectrum_mode::linear};
    core::pq16_shape s{};   // the h x h product's route's shape (and its ranks) first
    unsigned w = 1;
    if (mul_route_shape(h, h, width, tu, s, w) && spectrum_query_on(s, uses, 1 + nkt, sp, tu, w).ok()) return true;
    // NTT48: both products as the middle product of a (2h + 1 limbs: the fn-limb factor, zero above via actual_an) by y
    if (mulmid_route_ntt48(2 * h + 1, h, width, tu, sp)) return true;
    return width <= 1 && spectrum_query(0, uses, 1 + nkt, sp, tu).ok();   // a team: only where its route runs PQ16
}

}  // namespace fp_parts

namespace {

// y times f (fn <= h limbs): the top limbs from h of the product (PQ16/linear NTT48: RP + h; middle NTT48: the middle
// product of [f, 0^(2h + 1 - fn)] by y via virtual high zeros, its window's limbs from 1, the window floored). Returns them.
const limb *km_spec_top(const spectrum_plan &sp, const void *tab, const exec &e, limb *RP, const limb *f, int64_t fn,
                        const void *ys, const limb *Y, int64_t h, const tuning &tu) noexcept {
    if (sp.kind == uint8_t(spectrum_kind::ntt48) && sp.ntt.middle) {
        spectrum_apply(sp, tab, e, RP, f, size_t(2 * h + 1), ys, Y, size_t(h), spectrum_mode::middle, tu, nullptr, 0,
                       size_t(fn));
        window_floor(RP, h + 2);
        return RP + 1;
    }
    spectrum_apply(sp, tab, e, RP, f, size_t(fn), ys, Y, size_t(h), spectrum_mode::linear, tu);
    return RP + h;
}
// A km level's products with y's spectrum held: the residual's product (`residual` adds it to a quote) on what the hold
// leaves, the level's need the hold and the larger of an application and the residual's frame (or smallest step).
template <class R> void add_held(quotes &q, const spectrum_plan &sp, int64_t h, const mul_limits &rest, R &&residual) noexcept {
    const uint64_t hold = spec_hold_bytes(sp);
    const bool short_room = rest.memory_bytes && rest.memory_bytes <= hold;
    const mul_limits rest2{!rest.memory_bytes ? 0 : short_room ? 1 : rest.memory_bytes - hold, rest.threads};
    quotes r;
    residual(r, rest2);
    if (r.hard) {
        q.add(r.st, 0);
        return;
    }
    const uint64_t need = hold + spec_level_need(sp, h, r.bytes);
    q.add(rest.memory_bytes && need > rest.memory_bytes ? insufficient(need, rest.memory_bytes) : ok_status(), need);
}

// spec, sp: div_spec's (the query plans y's spectrum once).
status div_quote(int64_t k, int64_t nb, bool spec, const spectrum_plan &sp, const mul_limits &rest, uint64_t &bytes,
                 const tuning &tu) noexcept {
    const div_bufs sz = div_sizes(k, nb, spec);
    quotes q;
    add_inv(q, sz.h, nb, rest, tu);   // on Y alone
    auto residual = [&](quotes &r, const mul_limits &lim) {
        if (nb <= sz.h) add_mul(r, uint64_t(sz.h), uint64_t(nb), false, lim, tu);
        else add_mulmid(r, uint64_t(k + 3), uint64_t(sz.h), lim, tu, size_t(sz.a));   // A its spare
    };
    const uint64_t later = div_later_bytes(sz);
    const mul_limits rest2 = later_limits(rest, later);
    quotes r;
    if (spec) {
        add_held(r, sp, sz.h, rest2, residual);
    } else {
        add_high(r, sz.h, rest2, tu);
        residual(r, rest2);
        add_high(r, sz.kt, rest2, tu);
    }
    add_after(q, later, r, rest);
    bytes = q.bytes;
    return q.st;
}

status div_run(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t k, fp_method m, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const int64_t na = fp::len(a.ns), nbf = fp::len(b.ns), nb = nbf < k + 2 ? nbf : k + 2, e_q = a.e - b.e + 1;
    // km_spec: y's spectrum held through the correction (Q0, H: the top limbs of the linear products by it)
    spectrum_plan sp;
    const div_bufs s0 = div_sizes(k, nb);
    const bool spec = m == fp_method::km_spec && km_spec_plan(s0.h, &s0.kt, 1, e.team.t ? e.team.width : 1, sp, tu);
    const div_bufs sz = div_sizes(k, nb, spec);
    const int64_t h = sz.h, kt = sz.kt, K = k + 2, len = K - h + 2;
    const limb *bd = b.d + (nbf - nb);   // b's top k + 2 limbs
    if (e.stack.room(1) < div_first_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *Y = opt_take(e.stack, sz.y);
    status st = inv_into(e, Y, b, h, tu);   // y = 1/|b| at grid 1 - eb - h
    if (!st.ok()) return st;
    if (e.stack.room(1) < div_later_bytes(sz)) return insufficient(0, 0);   // the buffers the reciprocal does not need
    limb *Q0 = opt_take(e.stack, sz.q0), *A = opt_take(e.stack, sz.a);
    limb *W = opt_take(e.stack, sz.w), *H = opt_take(e.stack, sz.hh), *Q = A;   // A is spent when Q is written
    const limb *at = a.d + (na - h);         // q0 = high(a's top h limbs, y): grid e_q - h
    if (na < h) {
        exec_zero(e, W, size_t(h - na));
        exec_copy(e, W + (h - na), a.d, size_t(na));
        at = W;
    }
    const void *tab = nullptr;
    void *ys = nullptr;
    frame_scope hold(e.stack);
    if (spec) {
        if (e.stack.room(1) < spec_hold_bytes(sp) + spec_level_need(sp, h, 0)) return insufficient(0, 0);
        tab = spectrum_tables(sp, e.stack, e.team);
        ys = e.stack.take(size_t(sp.spectrum_bytes), 64);
        spectrum_forward(sp, tab, e, ys, Y, size_t(h));
        frame_scope products(e.stack);   // the products' buffer, released for the residual's product
        limb *RP = e.stack.take<limb>(size_t(km_spec_limbs(sp, h)));
        exec_copy(e, Q0, km_spec_top(sp, tab, e, RP, at, h, ys, Y, h, tu), size_t(h));   // a_h y: Q0 its top h limbs
    } else {
        st = high_fresh(high_method(h, tu), e, Q0, at, Y, h, tu);
        if (!st.ok()) return st;
    }
    if (nb <= h) {   // b q0 exact; its window [h - 1, K + 1) at P = (b q0) B^(K - nb)
        st = mul_call(e, A, Q0, size_t(h), bd, size_t(nb), tu);
        if (!st.ok()) return st;
        const int64_t off = h - 1 - (K - nb);
        for (int64_t i = 0; i < len; ++i) {
            const int64_t j = i + off;
            W[i] = j >= 0 && j < nb + h ? A[j] : 0;
        }
    } else {         // the window of [b_K, 0] q0
        if (nb >= K) {
            st = mulmid_fresh(e, W, bd + (nb - K), size_t(K + 1), Q0, size_t(h), tu, A, size_t(sz.a), size_t(K));
        } else {
            exec_zero(e, A, size_t(K - nb));
            exec_copy(e, A + (K - nb), bd, size_t(nb));
            A[K] = 0;
            st = mulmid_fresh(e, W, A, size_t(K + 1), Q0, size_t(h), tu, A, size_t(sz.a));   // A: its spare (then Q)
        }
        if (!st.ok()) return st;
    }
    // the residual r = a - b q0 at the window (a's limbs from na - K), signed; its top kt limbs times y
    (void)sub_from_on(e, W, a.d, na, na - K, len);
    const bool pos = !(W[len - 1] >> 63);
    if (!pos) negate_on(e, W, len);
    const limb *Ht = H;
    if (spec) {   // R_w y: H its top kt limbs, in the products' buffer (held to the end)
        Ht = km_spec_top(sp, tab, e, e.stack.take<limb>(size_t(km_spec_limbs(sp, h))), W + (len - kt), kt, ys, Y, h, tu);
    } else {
        st = high_fresh(high_method(kt, tu), e, H, Y + (h - kt), W + (len - kt), kt, tu);
        if (!st.ok()) return st;
    }
    // q = Q0 B^(k + 1 - h) +- H at grid L2 - 1; z its top k limbs (z untouched until here), assembled in z: Q's limbs
    // from 1 (its guard limb Q[0] dropped) as newton_update makes them (2026-11-03: through Q and a copy into z, two
    // full-length copies, 23 ms of a 16-rank division at 52M limbs)
    const int64_t w = k + 1 - h;
    (void)Q;
    exec_copy(e, z + (w - 1), Q0, size_t(h));   // Q[w .. w + h) = Q0
    if (pos) {   // Q = Q0 B^w + H: Q[1 .. w) = H[1 .. w), H's top two limbs added at w; an overflow clamps to all ones
        exec_copy(e, z, Ht + 1, size_t(w - 1));
        limb c = core::add_n(z + (w - 1), z + (w - 1), Ht + w, 2);
        c = core::add_1(z + (w + 1), size_t(h - 2), c);
        if (c) std::memset(z, 0xff, size_t(k) * 8);
    } else {     // Q = Q0 B^w - H: the low w limbs ~H + 1 (Q[0]'s carry: H[0] = 0), the borrow 1 - their carry out
        not_copy(e, z, Ht + 1, size_t(w - 1));
        const limb borrow = 1 - core::add_1(z, size_t(w - 1), Ht[0] == 0 ? 1 : 0);
        limb bw = core::sub_n(z + (w - 1), z + (w - 1), Ht + w, 2, borrow);
        bw = core::sub_1(z + (w + 1), size_t(h - 2), bw);
        SBN4_INVARIANT(!bw, "fp div: the quotient stays positive");
        (void)bw;
    }
    int64_t zn = k, ze = e_q;
    while (zn && !z[zn - 1]) --zn, --ze;
    out = zn ? fxr{ze, uint64_t(zn) | ((a.ns ^ b.ns) & fp::sign_bit)} : fxr{0, 0};
    return ok_status();
}

// spec, sp: sqrt_spec's (the query plans y's spectrum once).
status sqrt_quote(int64_t k, int64_t nx, bool spec, const spectrum_plan &sp, const mul_limits &rest, uint64_t &bytes,
                  const tuning &tu) noexcept {
    const sqrt_bufs sz = sqrt_sizes(k, spec);
    const int64_t kts[2] = {k + 3 - sz.h, k + 4 - sz.h};   // kt for odd and even exponents
    quotes q;
    add_rsqrt(q, sz.h, nx, rest, tu);   // on Y alone
    const uint64_t later = sqrt_later_bytes(sz);
    const mul_limits rest2 = later_limits(rest, later);
    quotes r;
    if (spec) {
        add_held(r, sp, sz.h, rest2, [&](quotes &u, const mul_limits &lim) { add_mul(u, uint64_t(sz.h), uint64_t(sz.h), true, lim, tu); });
    } else {
        add_high(r, sz.h, rest2, tu);
        add_mul(r, uint64_t(sz.h), uint64_t(sz.h), true, rest2, tu);
        add_high(r, kts[0], rest2, tu);
        add_high(r, kts[1], rest2, tu);
    }
    add_after(q, later, r, rest);
    bytes = q.bytes;
    return q.st;
}

status sqrt_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, fp_method m, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const int64_t nxf = fp::len(x.ns), e_s = (x.e + 1) >> 1, e_r = (2 - x.e) >> 1, c0 = x.e + 2 * e_r;
    // km_spec: y's spectrum held through the correction (S0, H: the top limbs of the linear products by it)
    spectrum_plan sp;
    const int64_t h = sqrt_sizes(k).h, L = h + 3, kt = k + 2 + c0 - h, w = k + c0 - h, kts[2] = {k + 3 - h, k + 4 - h};
    const bool spec = m == fp_method::km_spec && km_spec_plan(h, kts, 2, e.team.t ? e.team.width : 1, sp, tu);
    const sqrt_bufs sz = sqrt_sizes(k, spec);
    if (e.stack.room(1) < sqrt_first_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *Y = opt_take(e.stack, sz.y);
    status st = rsqrt_into(e, Y, x, h, tu);   // y = 1/sqrt(x) at grid e_r - h
    if (!st.ok()) return st;
    if (e.stack.room(1) < sqrt_later_bytes(sz)) return insufficient(0, 0);   // the buffers the inverse root does not need
    limb *S0 = opt_take(e.stack, sz.s0), *P = opt_take(e.stack, sz.p);
    limb *W = opt_take(e.stack, sz.w), *H = opt_take(e.stack, sz.hh), *Q = P;   // P is spent when Q is written
    const limb *xt = x.d + (nxf - h);         // s0 = high(x's top h limbs, y): grid e_s + c0 - 1 - h
    if (nxf < h) {
        exec_zero(e, P, size_t(h - nxf));
        exec_copy(e, P + (h - nxf), x.d, size_t(nxf));
        xt = P;
    }
    const void *tab = nullptr;
    void *ys = nullptr;
    frame_scope hold(e.stack);
    if (spec) {
        if (e.stack.room(1) < spec_hold_bytes(sp) + spec_level_need(sp, h, 0)) return insufficient(0, 0);
        tab = spectrum_tables(sp, e.stack, e.team);
        ys = e.stack.take(size_t(sp.spectrum_bytes), 64);
        spectrum_forward(sp, tab, e, ys, Y, size_t(h));
        frame_scope products(e.stack);   // the products' buffer, released for the square
        limb *RP = e.stack.take<limb>(size_t(km_spec_limbs(sp, h)));
        exec_copy(e, S0, km_spec_top(sp, tab, e, RP, xt, h, ys, Y, h, tu), size_t(h));   // x_h y: S0 its top h limbs
    } else {
        st = high_fresh(high_method(h, tu), e, S0, xt, Y, h, tu);
        if (!st.ok()) return st;
    }
    st = sqr_call(e, P, S0, size_t(h), tu);   // S0^2 exact
    if (!st.ok()) return st;
    // the residual r = x - s0^2 at S0^2's positions [0, L) (x's limbs from nx + c0 - 2h), signed; |r|'s top kt limbs
    exec_copy(e, W, P, size_t(L));
    (void)sub_from_on(e, W, x.d, nxf, nxf + c0 - 2 * h, L);
    const bool pos = !(W[L - 1] >> 63);
    if (!pos) negate_on(e, W, L);
    if (spec) {   // R_w y: H its top kt limbs, in the products' buffer (held to the end)
        limb *RP = e.stack.take<limb>(size_t(km_spec_limbs(sp, h)));
        H = const_cast<limb *>(km_spec_top(sp, tab, e, RP, W + (h + 2 - c0 - kt), kt, ys, Y, h, tu));
    } else {
        st = high_fresh(high_method(kt, tu), e, H, Y + (h - kt), W + (h + 2 - c0 - kt), kt, tu);
        if (!st.ok()) return st;
    }
    halve(H, kt);
    // s = S0 B^w +- H/2 at grid e_s - k - 1, clamped below B^(k+1); z its limbs [1, k + 1)
    exec_copy(e, Q + w, S0, size_t(h));
    newton_update(e, Q, h, w, H, pos);
    if (c0 == 2 && Q[k + 1]) {
        std::memset(Q, 0xff, size_t(k + 1) * 8);
        Q[k + 1] = 0;
    }
    exec_copy(e, z, Q + 1, size_t(k));
    int64_t zn = k, ze = e_s;
    while (zn && !z[zn - 1]) --zn, --ze;
    out = zn ? fxr{ze, uint64_t(zn)} : fxr{0, 0};
    return ok_status();
}

// The km query of either operation: own buffers, then the products (and the half-size inverse) on what they leave.
template <class Q>
status km_query(fp_route_op op, int64_t k, int64_t kb, fp_method m, const mul_limits &lim, fp_plan &p, uint64_t own,
                Q &&quote) noexcept {
    fp_plan q{};
    q.k = k;
    q.kb = kb;
    q.threads = lim.threads ? lim.threads : 1;
    q.op = uint8_t(op);
    q.method = uint8_t(m);
    status u;
    u.c = code::unsupported;
    if (k <= 0) {
        q.kb = 0;
        q.method = uint8_t(fp_method::s_kernel);
        p = q;
        return ok_status();
    }
    if (m == fp_method::s_kernel || m == fp_method::short_div) {
        if (m == fp_method::s_kernel ? k > (op == fp_route_op::div ? core::fp::div_max_limbs : core::fp::root_max_limbs)
                                     : op != fp_route_op::div || kb > fp_short_limbs)
            return u;
        p = q;
        return ok_status();
    }
    if (m != fp_method::km && m != fp_method::km_root && m != fp_method::km_spec && m != fp_method::short_root) return u;
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    uint64_t bytes = 0;
    status r = quote(rest, bytes);
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok()) {
        r = quote(mul_limits{1, lim.threads}, bytes);
        if (!r.ok() && r.c != code::insufficient) return r;
        return insufficient(own + bytes, lim.memory_bytes);
    }
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

}  // namespace

// ---- short divisors (fp_method::short_div; docs/proofs/fp-large.md §8; the inverse: plan/fp_inv.cpp fp_inv_short) ----

// a / b = A B^(ea - na) / (D B^(eb - nb)): z = floor(A B^s / D) at grid ea - eb + 1 - k, s = nb - na + k - 1 (s < 0:
// A's low -s limbs dropped, the same floor); two limbs: A's top limb is the remainder in (below B <= D). k limbs, the
// top one may be zero (A >= B^(na - 1): z > B^(k - 2)).
fxr fp_div_short(limb *z, const fx &a, const fx &b, int64_t k) noexcept {
    const int64_t na = fp::len(a.ns), nb = fp::len(b.ns), e_top = a.e - b.e + 1;
    SBN4_REQUIRE(nb <= fp_short_limbs && k >= 1, "fp div short: a short divisor");
    int64_t s = nb - na + k - 1, nn = na;
    const limb *n = a.d;
    if (s < 0) n -= s, nn += s, s = 0;
    limb r[2] = {0, 0};
    if (nb == 2) r[0] = n[--nn];
    core::div_short(z, r, n, size_t(nn), size_t(s), b.d, size_t(nb));
    if (k == 1 && !z[0]) return {0, 0};   // |a / b| below one unit: zero
    return finish(z, k, e_top, (a.ns ^ b.ns) & fp::sign_bit);
}

status fp_div_query_method(int64_t k, int64_t nb, fp_method m, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_div, uint64_t(k), uint64_t(nb), unsigned(m), lim.memory_bytes, lim.threads, &tu);
    if (m == fp_method::km_root) {
        status u;
        u.c = code::unsupported;
        return u;
    }
    const int64_t kb = nb < k + 2 ? nb : k + 2;
    const unsigned width = lim.threads ? lim.threads : 1;
    spectrum_plan sp;
    const bool spec = k > 0 && div_spec(m, k, kb, width, sp, tu);
    return km_query(fp_route_op::div, k, kb, m, lim, p, k > 0 ? div_first_bytes(div_sizes(k, kb, spec)) : 0,
                    [&](const mul_limits &rest, uint64_t &bytes) { return div_quote(k, kb, spec, sp, rest, bytes, tu); });
}

status fp_div_query(int64_t k, int64_t nb, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    fp_method m = nb <= fp_short_limbs && k >= fp_short_div_min ? fp_method::short_div : fp_route_method(fp_route_op::div, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::div_max_limbs) m = fp_method::km;
    return fp_div_query_method(k, nb, m, lim, p, tu);
}

fxr fp_div_execute(const fp_plan &p, const exec &e, limb *z, const fx &a, const fx &b, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_div(z, &a, &b, 64 * (a.e - b.e + 1 - p.k) + 2);
    SBN4_REQUIRE(sbn4::algo::min<int64_t>(fp::len(b.ns), p.k + 2) == p.kb, "fp div: b of the plan's limbs");
    if (fp_method(p.method) == fp_method::short_div) return fp_div_short(z, a, b, p.k);
    fxr out{};
    const status st = div_run(e, out, z, a, b, p.k, fp_method(p.method), tu);
    SBN4_INVARIANT(st.ok(), "fp div: Karp-Markstein within the plan's quote");
    (void)st;
    return out;
}

status fp_div_fresh(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps, const tuning &tu) noexcept {
    const int64_t k = fp::div_need(a, b, leps);
    if (k <= 0) {
        out = {0, 0};
        return ok_status();
    }
    if (fp::len(b.ns) <= fp_short_limbs && k >= fp_short_div_min) {
        out = fp_div_short(z, a, b, k);
        return ok_status();
    }
    fp_method m = fp_route_method(fp_route_op::div, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::div_max_limbs) m = fp_method::km;
    if (m == fp_method::s_kernel) {
        out = sbn4_fp_div(z, &a, &b, leps);
        return ok_status();
    }
    const status st = div_run(e, out, z, a, b, k, m, tu);
    if (st.ok() || st.c != code::insufficient) return st;
    fp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_div_query_method(k, fp::len(b.ns), m,
                                         mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    SBN4_INVARIANT(!q.ok(), "fp div: the fresh path fails only where the query does");
    return q;
}

status fp_sqrt_query_method(int64_t k, int64_t nx, fp_method m, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_sqrt, uint64_t(k), uint64_t(nx), unsigned(m), lim.memory_bytes, lim.threads, &tu);
    const int64_t h = (k + 6) / 2, kb = nx < h + 3 ? nx : h + 3;
    if (m == fp_method::km_root && k > fp_sqrt_root_max) {
        status u;
        u.c = code::unsupported;
        return u;
    }
    if (m == fp_method::short_root) {
        if (nx > fp_short_limbs || (k > 0 && k < nx)) {   // k >= nx: x y within k limbs (docs/proofs/fp-large.md §8.3)
            status u;
            u.c = code::unsupported;
            return u;
        }
        return km_query(fp_route_op::sqrt, k, kb, m, lim, p, k > 0 ? sqrt_short_own_bytes(k, nx) : 0,
                        [&](const mul_limits &rest, uint64_t &bytes) {
                            fp_plan rp;
                            const status r = fp_rsqrt_query(k + 2, nx, rest, rp, tu);
                            bytes = r.ok() ? rp.frame_bytes : r.c == code::insufficient ? r.needed : 0;
                            return r;
                        });
    }
    if (m == fp_method::km_root) {
        if (k <= fp_sqrt_root_seed) {
            status u;
            u.c = code::unsupported;
            return u;
        }
        return km_query(fp_route_op::sqrt, k, kb, m, lim, p, sqrt_ext_own_bytes(sqrt_ext_sizes(k)),
                        [&](const mul_limits &rest, uint64_t &bytes) { return sqrt_ext_quote(k, rest, bytes, tu); });
    }
    const unsigned width = lim.threads ? lim.threads : 1;
    spectrum_plan sp;
    const bool spec = k > 0 && sqrt_spec(m, k, width, sp, tu);
    return km_query(fp_route_op::sqrt, k, kb, m, lim, p, k > 0 ? sqrt_first_bytes(sqrt_sizes(k, spec)) : 0,
                    [&](const mul_limits &rest, uint64_t &bytes) { return sqrt_quote(k, kb, spec, sp, rest, bytes, tu); });
}

status fp_sqrt_query(int64_t k, int64_t nx, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    fp_method m = nx <= fp_short_limbs && k >= fp_short_root_min ? fp_method::short_root : fp_route_method(fp_route_op::sqrt, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::root_max_limbs) m = fp_method::km;
    if (m == fp_method::km_root && (k > fp_sqrt_root_max || k <= fp_sqrt_root_seed)) m = fp_method::km;
    return fp_sqrt_query_method(k, nx, m, lim, p, tu);
}

fxr fp_sqrt_execute(const fp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_sqrt(z, &x, 64 * (((x.e + 1) >> 1) - p.k) + 2);
    SBN4_REQUIRE(sbn4::algo::min<int64_t>(fp::len(x.ns), (p.k + 6) / 2 + 3) == p.kb, "fp sqrt: x of the plan's limbs");
    fxr out{};
    const status st = fp_method(p.method) == fp_method::km_root      ? sqrt_ext_run(e, out, z, x, p.k, tu)
                      : fp_method(p.method) == fp_method::short_root ? sqrt_short_run(e, out, z, x, p.k, tu)
                                                                     : sqrt_run(e, out, z, x, p.k, fp_method(p.method), tu);
    SBN4_INVARIANT(st.ok(), "fp sqrt: Karp-Markstein within the plan's quote");
    (void)st;
    return out;
}

status fp_sqrt_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, const tuning &tu) noexcept {
    const int64_t k = fp::sqrt_need(x, leps);
    if (k <= 0) {
        out = {0, 0};
        return ok_status();
    }
    fp_method m = fp_route_method(fp_route_op::sqrt, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::root_max_limbs) m = fp_method::km;
    if (m == fp_method::s_kernel) {
        out = sbn4_fp_sqrt(z, &x, leps);
        return ok_status();
    }
    if (m == fp_method::km_root && (k > fp_sqrt_root_max || k <= fp_sqrt_root_seed)) m = fp_method::km;
    if (fp::len(x.ns) <= fp_short_limbs && k >= fp_short_root_min) m = fp_method::short_root;
    const status st = m == fp_method::km_root      ? sqrt_ext_run(e, out, z, x, k, tu)
                      : m == fp_method::short_root ? sqrt_short_run(e, out, z, x, k, tu)
                                                   : sqrt_run(e, out, z, x, k, m, tu);
    if (st.ok() || st.c != code::insufficient) return st;
    fp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_sqrt_query_method(k, fp::len(x.ns), m,
                                          mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    SBN4_INVARIANT(!q.ok(), "fp sqrt: the fresh path fails only where the query does");
    return q;
}

}  // namespace sbn4::plan
