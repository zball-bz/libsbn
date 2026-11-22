// SPDX-License-Identifier: LGPL-3.0-or-later
// fp rsqrt above the inline S range: the ladder of Newton and Halley levels (fp_method::newton, halley;
// docs/proofs/fp-large.md §3, §6). The shared level steps: plan/fp_inv.cpp; the rest: plan/fp_parts.hpp.
#include "common/algo.hpp"
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

// ---- rsqrt above the S tier: the ladder of Newton and Halley levels (fp_method::newton, halley; docs/proofs/fp-large.md
// §3, §6) ----

namespace fp_parts {

// rsqrt's ladder: ns[L] = k from the top level of method `top`, each level below by the route at its own size (the S
// kernel ends it, fp_inline_max at the latest); ty[i] the method of level i (ns[i - 1] -> ns[i]): newton n' <= 2n - 3,
// halley n' <= 3n - 4. Returns L.
int rsqrt_ladder(int64_t k, fp_method top, const tuning &tu, int64_t *ns, fp_method *ty) noexcept {
    int64_t dn[inv_levels_max + 1];
    fp_method dt[inv_levels_max + 1];
    int c = 0;
    fp_method m = top;
    dn[c] = k, dt[c] = m, ++c;
    for (int64_t n = k;;) {
        n = m == fp_method::halley ? (n + 6) / 3 : (n + 4) / 2;
        m = n <= fp_inline_max ? fp_method::s_kernel : fp_route_method(fp_route_op::rsqrt, n, tu);
        dn[c] = n, dt[c] = m, ++c;
        if (m == fp_method::s_kernel) break;
    }
    for (int i = 0; i < c; ++i) ns[i] = dn[c - 1 - i], ty[i] = dt[c - 1 - i];
    return c - 1;
}

}  // namespace fp_parts

namespace {

status rsqrt_level_quote(fp_method t, int64_t n, int64_t np, int64_t nx, const mul_limits &rest, uint64_t &bytes,
                         const tuning &tu) noexcept {
    quotes q;
    add_mul(q, uint64_t(n), uint64_t(n), true, rest, tu);
    if (t == fp_method::halley) {
        const int64_t K = np + 3, len = K - n + 3, lt = len - n + 3;
        if (nx <= n) add_mul(q, uint64_t(2 * n), uint64_t(nx), false, rest, tu);
        else add_mulmid(q, uint64_t(K + n + 2), uint64_t(2 * n), rest, tu, size_t(K + n + 4));   // XA its spare
        add_mul(q, uint64_t(lt), uint64_t(lt), true, rest, tu);
        add_mul(q, uint64_t(len - 1), uint64_t(n), false, rest, tu);   // C's window for odd and even exponents
        add_mul(q, uint64_t(len - 2), uint64_t(n), false, rest, tu);
    } else {
        if (nx <= n) add_mul(q, uint64_t(2 * n), uint64_t(nx), false, rest, tu);
        else add_mulmid(q, uint64_t(n + np + 4), uint64_t(np + 3), rest, tu, size_t(n + np + 6));   // S its spare
        add_high(q, np - n + 2, rest, tu);
    }
    bytes = q.bytes;
    return q.st;
}

}  // namespace

namespace {

// One Halley level n -> n' (docs/proofs/fp-large.md §6): y' = y (1 + e/2 + 3e^2/8), e = 1 - x y^2, |F| the residual at the
// scale B^(c0 - 1 - K) (K = n' + 3) in F[0 .. len), pos its sign; the correction into H (w + 2 limbs), returns its sign.
// Fails only as the products' fresh paths do.
status halley_level(const exec &e, const limb *yn, int64_t n, int64_t np, int64_t c0, const limb *xd, int64_t nx,
                    limb *S, limb *P, limb *XA, limb *F, limb *Q, limb *C, limb *PF, limb *H, bool &pc,
                    const tuning &tu) noexcept {
    const int64_t K = np + 3, len = K - n + 3, lt = len - n + 3, sh2 = K + 7 - c0 - 2 * n, w = np - n;
    status st = sqr_call(e, S, yn, size_t(n), tu);   // S = Y^2 exact
    if (!st.ok()) return st;
    bool pos;
    if (nx <= n) {   // e exact: E0 = -signed(S x mod B^(n+nx+1)), F = E0 B^(K + 1 - 2n - nx)
        st = mul_call(e, P, S, size_t(2 * n), xd, size_t(nx), tu);
        if (!st.ok()) return st;
        const int64_t m = n + nx + 1, o = K + 1 - 2 * n - nx;
        pos = P[m - 1] >> 63;
        if (pos) negate(P, m);
        exec_zero(e, F, size_t(len));
        exec_copy(e, F + o, P, size_t(m));
    } else {         // the window [2n - 1, K + n + 2) of [x_K, 0] S (x_K the top K limbs, zero-padded below a shorter x)
        if (nx >= K) {
            exec_copy(e, XA, xd + (nx - K), size_t(K));
        } else {
            exec_zero(e, XA, size_t(K - nx));
            exec_copy(e, XA + (K - nx), xd, size_t(nx));
        }
        exec_zero(e, XA + K, size_t(n + 2));
        st = mulmid_fresh(e, F, XA, size_t(K + n + 2), S, size_t(2 * n), tu, XA, size_t(K + n + 4));   // XA: its spare
        if (!st.ok()) return st;
        pos = residual_window(e, F, len);
    }
    // F2 = floor(Ft^2 / B^sh2), Ft = |F| without its low n - 3 limbs (e^2 at F's scale); Q = Ft^2, then 3 F2 in place
    st = sqr_call(e, Q, F + (n - 3), size_t(lt), tu);
    if (!st.ok()) return st;
    const int64_t l2 = 2 * lt - sh2;
    Q[sh2 + l2] = core::mul_1(Q + sh2, Q + sh2, size_t(l2), 3);
    const limb *T3 = Q + sh2;   // 3 F2, l2 + 1 <= len limbs
    // C = 4 sF |F| + 3 F2, signed: |C| in C, pc its sign
    limb top = 0;
    for (int64_t i = 0; i < len; ++i) {
        const limb v = F[i];
        C[i] = (v << 2) | top;
        top = v >> 62;
    }
    SBN4_INVARIANT(!top, "fp rsqrt: 4 |F| within its limbs");
    if (pos) {
        pc = true;
        const limb cy = core::add_n(C, C, T3, size_t(l2 + 1));
        SBN4_INVARIANT(!core::add_1(C + l2 + 1, size_t(len - l2 - 1), cy), "fp rsqrt: C within its limbs");
    } else {   // 3 F2 - 4 |F|
        int64_t i = len;
        while (i > 0 && (i - 1 > l2 ? C[i - 1] == 0 : C[i - 1] == T3[i - 1])) --i;
        const bool ge = i == 0 || (i - 1 > l2 ? true : C[i - 1] > T3[i - 1]);   // 4|F| >= 3 F2
        pc = !ge;
        if (ge) {
            const limb br = core::sub_n(C, C, T3, size_t(l2 + 1));
            (void)core::sub_1(C + l2 + 1, size_t(len - l2 - 1), br);
        } else {   // C = 3 F2 - 4 |F| (4 |F| < 3 F2: no limb of 4 |F| above l2 is set)
            (void)core::sub_n(C, T3, C, size_t(l2 + 1));
            exec_zero(e, C + l2 + 1, size_t(len - l2 - 1));
        }
    }
    // T = floor(Y |C|_w / (8 B^(n+1))), |C|_w = |C| without its low d = 3 - c0 limbs: H[0 .. w + 2)
    const int64_t d = 3 - c0, cw = len - d, tl = cw - 1;
    st = mul_call(e, PF, C + d, size_t(cw), yn, size_t(n), tu);
    if (!st.ok()) return st;
    const limb *T = PF + (n + 1);
    for (int64_t i = 0; i < tl; ++i) H[i] = (T[i] >> 3) | (i + 1 < tl ? T[i + 1] << 61 : 0);
    for (int64_t i = w + 2; i < tl; ++i) SBN4_CHECKED_INVARIANT(!H[i], "fp rsqrt: the Halley correction within w + 2 limbs");
    return ok_status();
}

}  // namespace

namespace fp_parts {

status rsqrt_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, fp_method top, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    int64_t ns[inv_levels_max + 1];
    fp_method ty[inv_levels_max + 1];
    const int L = rsqrt_ladder(k, top, tu, ns, ty);
    const int64_t nxf = fp::len(x.ns), nx = nxf < k + 3 ? nxf : k + 3, e_top = (2 - x.e) >> 1, c0 = x.e + 2 * e_top;
    const limb *xd = x.d + (nxf - nx);   // the limbs the ladder reads: the top k + 3
    const rsqrt_bufs sz = rsqrt_sizes(ns, ty, L, nx);
    if (e.stack.room(1) < rsqrt_own_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *Y = opt_take(e.stack, sz.y), *F = opt_take(e.stack, sz.f), *work = opt_take(e.stack, sz.work);
    int64_t n = ns[0];
    limb *yn = Y + (sz.y - n);
    place_seed(yn, n, sbn4_fp_rsqrt(yn, &x, 64 * (e_top - n) + 2), e_top);
    for (int i = 1; i <= L; ++i) {
        const int64_t np = ns[i], w = np - n, K = np + 3, kt = w + 2;
        const rsqrt_parts pt = rsqrt_parts_of(ty[i], n, np, nx);
        limb *S = work + pt.at[0], *P = work + pt.at[1], *XA = P, *C = work + pt.at[2], *Q = work + pt.at[3], *PF = Q;
        limb *H = work + pt.at[4];
        bool pos;
        status st;
        if (ty[i] == fp_method::halley) {
            st = halley_level(e, yn, n, np, c0, xd, nx, S, P, XA, F, Q, C, PF, H, pos, tu);
            if (!st.ok()) return st;
        } else {
            st = sqr_call(e, S, yn, size_t(n), tu);
            if (!st.ok()) return st;
            if (nx <= n) {   // e exact: S x; E0 = -signed(S x mod B^(n+nx+1)), F its limbs from nx - 1
                st = mul_call(e, P, S, size_t(2 * n), xd, size_t(nx), tu);
                if (!st.ok()) return st;
                const int64_t m = n + nx + 1;
                pos = P[m - 1] >> 63;
                if (pos) negate(P, m);
                exec_copy(e, F, P + (nx - 1), size_t(n + 2));
            } else {         // the window of [S, 0] x_K (x_K the top K limbs, zero-padded below a shorter x)
                const int64_t an = n + np + 4;
                exec_zero(e, S + 2 * n, size_t(an - 2 * n));
                const limb *xk = xd + (nx - K);
                if (nx < K) {
                    exec_zero(e, XA, size_t(K - nx));
                    exec_copy(e, XA + (K - nx), xd, size_t(nx));
                    xk = XA;
                }
                st = mulmid_fresh(e, F, S, size_t(an), xk, size_t(K), tu, S, size_t(an + 2));   // S: its spare
                if (!st.ok()) return st;
                pos = residual_window(e, F, n + 2);
            }
            st = high_fresh(high_method(kt, tu), e, H, yn + (n - kt), F + (n - c0 + 1 - w), kt, tu);
            if (!st.ok()) return st;
            halve(H, kt);
        }
        limb *yp = i == L ? z : Y + (sz.y - np);   // the top level writes z (untouched until here)
        if (i == L) exec_copy(e, z + w, yn, size_t(n));
        newton_update(e, yp, n, w, H, pos);
        yn = yp, n = np;
    }
    int64_t zn = k, ze = e_top;
    if (!z[k - 1]) --zn, --ze;
    out = {ze, uint64_t(zn)};
    return ok_status();
}

}  // namespace fp_parts

status fp_rsqrt_query_method(int64_t k, int64_t nx, fp_method m, const mul_limits &lim, fp_plan &p,
                             const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_rsqrt, uint64_t(k), uint64_t(nx), unsigned(m), lim.memory_bytes, lim.threads, &tu);
    fp_plan q{};
    q.k = k;
    q.kb = nx < k + 3 ? nx : k + 3;
    q.threads = lim.threads ? lim.threads : 1;
    q.op = uint8_t(fp_route_op::rsqrt);
    q.method = uint8_t(m);
    status u;
    u.c = code::unsupported;
    if (k <= 0) {   // zero: nothing runs
        q.kb = 0;
        q.method = uint8_t(fp_method::s_kernel);
        p = q;
        return ok_status();
    }
    if (m == fp_method::s_kernel) {
        if (k > core::fp::root_max_limbs) return u;
        p = q;
        return ok_status();
    }
    if (m != fp_method::newton && m != fp_method::halley) return u;
    int64_t ns[inv_levels_max + 1];
    fp_method ty[inv_levels_max + 1];
    const int L = rsqrt_ladder(k, m, tu, ns, ty);
    const uint64_t own = rsqrt_own_bytes(rsqrt_sizes(ns, ty, L, q.kb));
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    uint64_t sub = 0;
    bool fit = !short_room;
    for (int i = 1; i <= L && fit; ++i) {
        uint64_t bytes = 0;
        const status r = rsqrt_level_quote(ty[i], ns[i - 1], ns[i], q.kb, rest, bytes, tu);
        if (r.c == code::insufficient) fit = false;
        else if (!r.ok()) return r;
        else sub = sbn4::algo::max(sub, bytes);
    }
    if (!fit) {
        uint64_t need = 0;
        for (int i = 1; i <= L; ++i) {
            uint64_t bytes = 0;
            const status r = rsqrt_level_quote(ty[i], ns[i - 1], ns[i], q.kb, mul_limits{1, lim.threads}, bytes, tu);
            if (!r.ok() && r.c != code::insufficient) return r;
            need = sbn4::algo::max(need, bytes);
        }
        return insufficient(own + need, lim.memory_bytes);
    }
    q.frame_bytes = own + sub;
    p = q;
    return ok_status();
}

status fp_rsqrt_query(int64_t k, int64_t nx, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    fp_method m = fp_route_method(fp_route_op::rsqrt, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::root_max_limbs) m = fp_method::newton;
    return fp_rsqrt_query_method(k, nx, m, lim, p, tu);
}

fxr fp_rsqrt_execute(const fp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_rsqrt(z, &x, 64 * (((2 - x.e) >> 1) - p.k) + 2);
    SBN4_REQUIRE(sbn4::algo::min<int64_t>(fp::len(x.ns), p.k + 3) == p.kb, "fp rsqrt: x of the plan's limbs");
    fxr out{};
    const status st = rsqrt_run(e, out, z, x, p.k, fp_method(p.method), tu);
    SBN4_INVARIANT(st.ok(), "fp rsqrt: the ladder within the plan's quote");
    (void)st;
    return out;
}

status fp_rsqrt_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, const tuning &tu) noexcept {
    const int64_t k = fp::rsqrt_need(x, leps);
    if (k <= 0) {
        out = {0, 0};
        return ok_status();
    }
    fp_method m = fp_route_method(fp_route_op::rsqrt, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::root_max_limbs) m = fp_method::newton;
    if (m == fp_method::s_kernel) {
        out = sbn4_fp_rsqrt(z, &x, leps);
        return ok_status();
    }
    const status st = rsqrt_run(e, out, z, x, k, m, tu);
    if (st.ok() || st.c != code::insufficient) return st;
    fp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_rsqrt_query_method(k, fp::len(x.ns), m,
                                           mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    SBN4_INVARIANT(!q.ok(), "fp rsqrt: the fresh path fails only where the query does");
    return q;
}

}  // namespace sbn4::plan
