// SPDX-License-Identifier: LGPL-3.0-or-later
// fp mul and sqr above the inline S range (plan/fp.hpp; docs/design/fp-large.md): the S kernel, the full product's
// top or the middle product's window, by fp_route_method (plan/fp.cpp); the rest of the fp operations: plan/fp_parts.hpp.
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

status fp_mul_query_method(const fp::mulshape &s, bool square, fp_method m, const mul_limits &lim, fp_plan &p,
                           const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_mul, uint64_t(s.k), uint64_t(s.ka), uint64_t(s.kb), s.full, square, unsigned(m), lim.memory_bytes, lim.threads, &tu);
    fp_plan q{};
    q.k = s.k, q.ka = s.ka, q.kb = s.kb;
    q.threads = lim.threads ? lim.threads : 1;
    q.op = uint8_t(square ? fp_route_op::sqr : fp_route_op::mul);
    q.method = uint8_t(m);
    q.full = s.full;
    status u;
    u.c = code::unsupported;
    if (s.k <= 0 || !s.ka || !s.kb) {   // zero: nothing runs
        q.method = uint8_t(fp_method::s_kernel);
        p = q;
        return ok_status();
    }
    if (m == fp_method::s_kernel) {
        if (s.k > core::fp::mul_max_limbs) return u;
        p = q;
        return ok_status();
    }
    if (m == fp_method::middle && (s.full || square)) return u;
    if (m != fp_method::full && m != fp_method::middle) return u;
    const uint64_t own = own_bytes(s, m);
    // The product's query on what the own buffers leave (at least 1 byte: 0 would mean no limit); below the own
    // buffers, needed = they plus the product's smallest step.
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    status r;
    uint64_t sub = 0;
    if (m == fp_method::full) {
        mul_plan mp;
        const uint64_t hi = uint64_t(s.ka > s.kb ? s.ka : s.kb), lo = uint64_t(s.ka > s.kb ? s.kb : s.ka);
        r = mul_query(hi, lo, square, rest, mp, tu);
        sub = mp.frame_bytes;
    } else {
        mulmid_plan mp;
        r = mulmid_query(uint64_t(2 * s.k), uint64_t(s.k), rest, mp, tu, size_t(middle_room(s.k)));
        sub = mp.frame_bytes;
    }
    if (r.c == code::insufficient) return insufficient(own + r.needed, lim.memory_bytes);
    if (!r.ok()) return r;
    if (short_room) return insufficient(own + sub, lim.memory_bytes);
    q.frame_bytes = own + sub;
    p = q;
    return ok_status();
}

status fp_mul_query(const fp::mulshape &s, bool square, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    fp_method m = fp_route_method(square ? fp_route_op::sqr : fp_route_op::mul, s.k, tu);
    if (m == fp_method::middle && s.full) m = fp_method::full;   // the window needs the high shape
    if (m == fp_method::s_kernel && s.k > core::fp::mul_max_limbs) m = fp_method::full;
    return fp_mul_query_method(s, square, m, lim, p, tu);
}

fxr fp_mul_execute(const fp_plan &p, const exec &e, limb *z, const fx &a, const fx &b, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const bool square = p.op == uint8_t(fp_route_op::sqr);
    const int64_t na = fp::len(a.ns), nb = fp::len(b.ns);
    if (p.k <= 0 || !na || !nb) return {0, 0};
    const int64_t top = a.e + b.e;
    switch (fp_method(p.method)) {
    case fp_method::s_kernel: {
        const int64_t leps = 64 * (top - p.k) + 2;   // the grid L2 = ea + eb - k
        return square ? sbn4_fp_sqr(z, &a, leps) : sbn4_fp_mul(z, &a, &b, leps);
    }
    case fp_method::full: {
        const uint64_t sign = square ? 0 : (a.ns ^ b.ns) & fp::sign_bit;
        const limb *A = a.d + (na - p.ka), *B = b.d + (nb - p.kb);
        frame_scope scope(e.stack);
        limb *P = p.full ? z : e.stack.take<limb>(size_t(2 * p.k));
        const size_t hi = size_t(p.ka > p.kb ? p.ka : p.kb), lo = size_t(p.ka > p.kb ? p.kb : p.ka);
        const limb *H = p.ka >= p.kb ? A : B, *L = p.ka >= p.kb ? B : A;
        const status st = square ? sqr_call(e, P, A, size_t(p.ka), tu) : mul_call(e, P, H, hi, L, lo, tu);
        SBN4_INVARIANT(st.ok(), "fp mul: the product within the plan's quote");
        (void)st;
        if (p.full) return finish(z, p.ka + p.kb, top, sign);
        exec_copy(e, z, P + p.k, size_t(p.k));
        return finish(z, p.k, top, sign);
    }
    case fp_method::middle: {
        const uint64_t sign = (a.ns ^ b.ns) & fp::sign_bit;
        const limb *A = a.d + (na - p.k), *B = b.d + (nb - p.k);
        frame_scope scope(e.stack);
        limb *X = e.stack.take<limb>(size_t(middle_room(p.k))), *W = e.stack.take<limb>(size_t(p.k + 1));
        exec_copy(e, X, A, size_t(p.k));
        exec_zero(e, X + p.k, size_t(p.k));
        const status st = mulmid_fresh(e, W, X, size_t(2 * p.k), B, size_t(p.k), tu, X, size_t(middle_room(p.k)));
        SBN4_INVARIANT(st.ok(), "fp mul: the middle product within the plan's quote");
        (void)st;
        exec_copy(e, z, W + 1, size_t(p.k));
        return finish(z, p.k, top, sign);
    }
    default: break;   // newton: not a product's method
    }
    return {0, 0};
}

status fp_mul_fresh(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps, bool square,
                    const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const fp::mulshape s = fp::mul_shape(a, b, leps);
    fp_plan p;
    const unsigned threads = e.team.t ? e.team.width : 1;
    if (s.k <= 0 || !s.ka || !s.kb) {
        out = {0, 0};
        return ok_status();
    }
    fp_method m = fp_route_method(square ? fp_route_op::sqr : fp_route_op::mul, s.k, tu);
    if (m == fp_method::middle && s.full) m = fp_method::full;
    if (m == fp_method::s_kernel && s.k > core::fp::mul_max_limbs) m = fp_method::full;
    if (m == fp_method::s_kernel) {
        out = square ? sbn4_fp_sqr(z, &a, leps) : sbn4_fp_mul(z, &a, &b, leps);
        return ok_status();
    }
    // The own buffers where they fit; the products decide on the rest of the frame (their fresh paths: the same
    // rules as their queries) and fail before writing anything.
    p.k = s.k, p.ka = s.ka, p.kb = s.kb, p.full = s.full, p.method = uint8_t(m), p.threads = threads;
    p.op = uint8_t(square ? fp_route_op::sqr : fp_route_op::mul);
    if (e.stack.room(1) < own_bytes(s, m)) {
        const status q = fp_mul_query_method(s, square, m, mul_limits{e.stack.room(1) ? e.stack.room(1) : 1, threads}, p, tu);
        if (!q.ok()) return q;
    }
    const int64_t na = fp::len(a.ns), nb = fp::len(b.ns), top = a.e + b.e;
    frame_scope scope(e.stack);
    if (m == fp_method::full) {
        const uint64_t sign = square ? 0 : (a.ns ^ b.ns) & fp::sign_bit;
        const limb *A = a.d + (na - s.ka), *B = b.d + (nb - s.kb);
        limb *P = s.full ? z : e.stack.take<limb>(size_t(2 * s.k));
        const size_t hi = size_t(s.ka > s.kb ? s.ka : s.kb), lo = size_t(s.ka > s.kb ? s.kb : s.ka);
        const limb *H = s.ka >= s.kb ? A : B, *L = s.ka >= s.kb ? B : A;
        status st = square ? sqr_call(e, P, A, size_t(s.ka), tu) : mul_call(e, P, H, hi, L, lo, tu);
        if (!st.ok()) {
            if (st.c == code::insufficient) st.needed += own_bytes(s, m);
            return st;
        }
        if (s.full) {
            out = finish(z, s.ka + s.kb, top, sign);
            return ok_status();
        }
        exec_copy(e, z, P + s.k, size_t(s.k));
        out = finish(z, s.k, top, sign);
        return ok_status();
    }
    const uint64_t sign = (a.ns ^ b.ns) & fp::sign_bit;
    const limb *A = a.d + (na - s.k), *B = b.d + (nb - s.k);
    limb *X = e.stack.take<limb>(size_t(middle_room(s.k))), *W = e.stack.take<limb>(size_t(s.k + 1));
    exec_copy(e, X, A, size_t(s.k));
    exec_zero(e, X + s.k, size_t(s.k));
    status st = mulmid_fresh(e, W, X, size_t(2 * s.k), B, size_t(s.k), tu, X, size_t(middle_room(s.k)));
    if (!st.ok()) {
        if (st.c == code::insufficient) st.needed += own_bytes(s, m);
        return st;
    }
    exec_copy(e, z, W + 1, size_t(s.k));
    out = finish(z, s.k, top, sign);
    return ok_status();
}

}  // namespace sbn4::plan
