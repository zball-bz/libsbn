// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations above the inline S range (plan/fp.hpp, docs/design/fp-large.md, docs/proofs/fp-large.md).
#include "plan/fp.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using fp::fx;
using fp::fxr;
using fp::limb;

// The rule without a table (fp_route_method): the S kernel up to these k (2026-10-26, k = 512: fmul 5.2 us against
// sbn4::mul 4.3 us, the crossover near 400; fsqr 3.0 against sbn4::sqr 3.1 us), the full product above.
constexpr int64_t rule_s_mul = 400, rule_s_sqr = 512;

// The method's own buffers, each a 64-byte aligned take (plan/mul.hpp take_bytes: its alignment included): the high
// shape's product (full), the zero-extended long window and the window (middle).
uint64_t own_bytes(const fp::mulshape &s, fp_method m) noexcept {
    if (m == fp_method::full) return s.full ? 0 : take_bytes(uint64_t(2 * s.k) * sizeof(limb));
    if (m == fp_method::middle) return take_bytes(uint64_t(2 * s.k) * sizeof(limb)) + take_bytes(uint64_t(s.k + 1) * sizeof(limb));
    return 0;
}

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}

// The result's exponent and length: the product's top position ea + eb, its limbs n (one zero limb at the top at most:
// the operands' top limbs are nonzero).
fxr finish(const limb *z, int64_t n, int64_t top, uint64_t sign) noexcept {
    if (!z[n - 1]) --n, --top;
    return {top, uint64_t(n) | sign};
}

}  // namespace

bool fp_entry_runs(fp_route_op op, const fp_entry &e, uint32_t last) noexcept {
    if (e.param[0] || e.param[1] || e.param[2]) return false;
    switch (op) {
    case fp_route_op::mul:
    case fp_route_op::sqr:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(fp::mul_max_limbs);
        case fp_method::full: return true;
        case fp_method::middle: return op == fp_route_op::mul;
        }
        return false;
    default: return false;   // inv, rsqrt, div, sqrt: no routes yet (docs/design/fp-large.md steps 2-4)
    }
}

fp_method fp_route_method(fp_route_op op, int64_t k, const tuning &tu) noexcept {
    const fp_route &r = tu.fp[unsigned(op)];
    if (r.key.count) return k < int64_t(r.first_k) ? fp_method::s_kernel : fp_method(query(r.key, uint64_t(k)).method);
    switch (op) {
    case fp_route_op::mul: return k <= rule_s_mul ? fp_method::s_kernel : fp_method::full;
    case fp_route_op::sqr: return k <= rule_s_sqr ? fp_method::s_kernel : fp_method::full;
    default: return fp_method::s_kernel;
    }
}

status fp_mul_query_method(const fp::mulshape &s, bool square, fp_method m, const mul_limits &lim, fp_plan &p,
                           const tuning &tu) noexcept {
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
        if (s.k > fp::mul_max_limbs) return u;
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
        r = mulmid_query(uint64_t(2 * s.k), uint64_t(s.k), rest, mp, tu);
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
    if (m == fp_method::s_kernel && s.k > fp::mul_max_limbs) m = fp_method::full;
    return fp_mul_query_method(s, square, m, lim, p, tu);
}

fxr fp_mul_execute(const fp_plan &p, const exec &e, limb *z, const fx &a, const fx &b, const tuning &tu) noexcept {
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
        const status st = square ? sbn4::sqr(e, P, A, size_t(p.ka), tu) : sbn4::mul(e, P, H, hi, L, lo, tu);
        SBN4_INVARIANT(st.ok(), "fp mul: the product within the plan's quote");
        (void)st;
        if (p.full) return finish(z, p.ka + p.kb, top, sign);
        std::memcpy(z, P + p.k, size_t(p.k) * 8);
        return finish(z, p.k, top, sign);
    }
    case fp_method::middle: {
        const uint64_t sign = (a.ns ^ b.ns) & fp::sign_bit;
        const limb *A = a.d + (na - p.k), *B = b.d + (nb - p.k);
        frame_scope scope(e.stack);
        limb *X = e.stack.take<limb>(size_t(2 * p.k)), *W = e.stack.take<limb>(size_t(p.k + 1));
        std::memcpy(X, A, size_t(p.k) * 8);
        std::memset(X + p.k, 0, size_t(p.k) * 8);
        const status st = sbn4::mulmid(e, W, X, size_t(2 * p.k), B, size_t(p.k), tu);
        SBN4_INVARIANT(st.ok(), "fp mul: the middle product within the plan's quote");
        (void)st;
        std::memcpy(z, W + 1, size_t(p.k) * 8);
        return finish(z, p.k, top, sign);
    }
    }
    return {0, 0};
}

status fp_mul_fresh(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps, bool square,
                    const tuning &tu) noexcept {
    const fp::mulshape s = fp::mul_shape(a, b, leps);
    fp_plan p;
    const unsigned threads = e.team.t ? e.team.width : 1;
    if (s.k <= 0 || !s.ka || !s.kb) {
        out = {0, 0};
        return ok_status();
    }
    fp_method m = fp_route_method(square ? fp_route_op::sqr : fp_route_op::mul, s.k, tu);
    if (m == fp_method::middle && s.full) m = fp_method::full;
    if (m == fp_method::s_kernel && s.k > fp::mul_max_limbs) m = fp_method::full;
    if (m == fp_method::s_kernel) {
        out = square ? sbn4_fp_sqr(z, &a, leps) : sbn4_fp_mul(z, &a, &b, leps);
        return ok_status();
    }
    // The own buffers where they fit; the products decide on the rest of the frame (their fresh paths: the same
    // rules as their queries) and fail before writing anything.
    p.k = s.k, p.ka = s.ka, p.kb = s.kb, p.full = s.full, p.method = uint8_t(m), p.threads = threads;
    p.op = uint8_t(square ? fp_route_op::sqr : fp_route_op::mul);
    if (e.stack.room(64) < own_bytes(s, m)) {
        const status q = fp_mul_query_method(s, square, m, mul_limits{e.stack.room(64) ? e.stack.room(64) : 1, threads}, p, tu);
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
        status st = square ? sbn4::sqr(e, P, A, size_t(s.ka), tu) : sbn4::mul(e, P, H, hi, L, lo, tu);
        if (!st.ok()) {
            if (st.c == code::insufficient) st.needed += own_bytes(s, m);
            return st;
        }
        if (s.full) {
            out = finish(z, s.ka + s.kb, top, sign);
            return ok_status();
        }
        std::memcpy(z, P + s.k, size_t(s.k) * 8);
        out = finish(z, s.k, top, sign);
        return ok_status();
    }
    const uint64_t sign = (a.ns ^ b.ns) & fp::sign_bit;
    const limb *A = a.d + (na - s.k), *B = b.d + (nb - s.k);
    limb *X = e.stack.take<limb>(size_t(2 * s.k)), *W = e.stack.take<limb>(size_t(s.k + 1));
    std::memcpy(X, A, size_t(s.k) * 8);
    std::memset(X + s.k, 0, size_t(s.k) * 8);
    status st = sbn4::mulmid(e, W, X, size_t(2 * s.k), B, size_t(s.k), tu);
    if (!st.ok()) {
        if (st.c == code::insufficient) st.needed += own_bytes(s, m);
        return st;
    }
    std::memcpy(z, W + 1, size_t(s.k) * 8);
    out = finish(z, s.k, top, sign);
    return ok_status();
}

fp_info fp_describe(const fp_plan &p, const tuning &tu) noexcept {
    fp_info d{};
    d.method = fp_method(p.method);
    const uint64_t own = own_bytes(fp::mulshape{p.k, p.ka, p.kb, p.full != 0}, d.method);
    const mul_limits rest{p.frame_bytes > own ? p.frame_bytes - own : 1, p.threads};
    if (d.method == fp_method::full) {
        mul_plan mp;
        const uint64_t hi = uint64_t(p.ka > p.kb ? p.ka : p.kb), lo = uint64_t(p.ka > p.kb ? p.kb : p.ka);
        if (mul_query(hi, lo, p.op == uint8_t(fp_route_op::sqr), rest, mp, tu).ok()) d.product = mul_describe(mp);
    } else if (d.method == fp_method::middle) {
        mulmid_plan mp;
        if (mulmid_query(uint64_t(2 * p.k), uint64_t(p.k), rest, mp, tu).ok()) {
            const mulmid_info mi = mulmid_describe(mp);
            d.product = mi.product;
            d.c_min = mi.c_min, d.c_max = mi.c_max;
        }
    } else {
        d.product.algorithm = mul_algorithm::u52;
        d.product.width = 1;
    }
    return d;
}

}  // namespace sbn4::plan
