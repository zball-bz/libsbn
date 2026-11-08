// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations above the inline S range (plan/fp.hpp, docs/design/fp-large.md, docs/proofs/fp-large.md).
#include "plan/fp.hpp"
#include "common/query_count.hpp"
#include "plan/linear.hpp"
#include "plan/spectrum.hpp"
#include "core/div_short.hpp"
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

namespace {

using fp::fx;
using fp::fxr;
using fp::limb;

// The rule without a table (fp_route_method): the S kernel up to these k (2026-10-26, k = 512: fmul 5.2 us against
// sbn4::mul 4.3 us, the crossover near 400; fsqr 3.0 against sbn4::sqr 3.1 us), the full product above.
constexpr int64_t rule_s_mul = 400, rule_s_sqr = 512;
// inv (2026-10-26, k = 512: the S kernel 4.8 us against about 4 us for a Newton level from 258 limbs on its seed).
constexpr int64_t rule_s_inv = 400;
// rsqrt (2026-10-26, k = 512: the S kernel 6.8 us, about what a ladder level from 258 limbs on its seed takes).
constexpr int64_t rule_s_rsqrt = 512;
// div, sqrt (2026-10-26): the S kernels to their end (Karp-Markstein on the ladders above).
constexpr int64_t rule_s_div = 512, rule_s_sqrt = 512;

// The method's own buffers, each a 64-byte aligned take (plan/mul.hpp take_bytes: its alignment included): the high
// shape's product (full), the zero-extended long window (two limbs more: the middle product's spare, its ring's result
// in it) and the window (middle).
constexpr int64_t middle_room(int64_t k) noexcept { return 2 * k + 2; }
uint64_t own_bytes(const fp::mulshape &s, fp_method m) noexcept {
    if (m == fp_method::full) return s.full ? 0 : take_bytes(uint64_t(2 * s.k) * sizeof(limb));
    if (m == fp_method::middle)
        return take_bytes(uint64_t(middle_room(s.k)) * sizeof(limb)) + take_bytes(uint64_t(s.k + 1) * sizeof(limb));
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
        case fp_method::s_kernel: return last <= uint32_t(core::fp::mul_max_limbs);
        case fp_method::full: return true;
        case fp_method::middle: return op == fp_route_op::mul;
        default: return false;
        }
    case fp_route_op::inv:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(core::fp::div_max_limbs);
        case fp_method::newton:
        case fp_method::newton_spec: return true;
        default: return false;
        }
    case fp_route_op::rsqrt:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(core::fp::root_max_limbs);
        case fp_method::newton:
        case fp_method::halley: return true;
        default: return false;
        }
    case fp_route_op::div:
    case fp_route_op::sqrt:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(op == fp_route_op::div ? core::fp::div_max_limbs : core::fp::root_max_limbs);
        case fp_method::km:
        case fp_method::km_spec: return true;
        case fp_method::km_root: return op == fp_route_op::sqrt && last <= uint32_t(fp_sqrt_root_max);
        default: return false;
        }
    }
    return false;
}

fp_method fp_route_method(fp_route_op op, int64_t k, const tuning &tu) noexcept {
    const fp_route &r = tu.fp[unsigned(op)];
    if (r.key.count) return k < int64_t(r.first_k) ? fp_method::s_kernel : fp_method(query(r.key, uint64_t(k)).method);
    switch (op) {
    case fp_route_op::mul: return k <= rule_s_mul ? fp_method::s_kernel : fp_method::full;
    case fp_route_op::sqr: return k <= rule_s_sqr ? fp_method::s_kernel : fp_method::full;
    case fp_route_op::inv: return k <= rule_s_inv ? fp_method::s_kernel : fp_method::newton;
    case fp_route_op::rsqrt: return k <= rule_s_rsqrt ? fp_method::s_kernel : fp_method::newton;
    case fp_route_op::div: return k <= rule_s_div ? fp_method::s_kernel : fp_method::km;
    case fp_route_op::sqrt: return k <= rule_s_sqrt ? fp_method::s_kernel : fp_method::km;
    }
}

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

// ---- inv above the S tier: the Newton ladder (fp_method::newton; docs/proofs/fp-large.md §2) ----

namespace {

constexpr int inv_levels_max = 64;

// The high product's method at k: the fmul route's (its methods are the high shape's).
fp_method high_method(int64_t k, const tuning &tu) noexcept {
    const fp_method m = fp_route_method(fp_route_op::mul, k, tu);
    return m == fp_method::s_kernel && k > core::fp::mul_max_limbs ? fp_method::full : m;
}

// The high product of two k-limb integers of any values (top limbs may be zero): h[0 .. k) with A B / B^k - h in
// (-1/B, 2) (docs/proofs/fp-large.md §2.3). s_kernel core::mulhigh (floor - {0, 1}); full the product's top
// half (floor); middle the window [k - 1, 2k) of [A, 0] x B cut by one limb (floor + {-1, 0, 1}): T + c = -1 at T = 0
// wraps to all ones, which no product reads (T <= B^(k+1) - 2B), so it is 0. The own buffers as fp_mul_query_method's
// for the high shape {k, k, k}; fails only for the frame (insufficient, needed 0: the caller's query has it) or as the
// products' fresh paths do, before writing h.
status high_fresh(fp_method m, const exec &e, limb *h, const limb *A, const limb *B, int64_t k, const tuning &tu) noexcept {
    if (m == fp_method::s_kernel) {
        core::mulhigh(h, A, B, size_t(k));
        return ok_status();
    }
    if (e.stack.room(1) < own_bytes(fp::mulshape{k, k, k, false}, m)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    if (m == fp_method::full) {
        limb *P = e.stack.take<limb>(size_t(2 * k));
        const status st = mul_call(e, P, A, size_t(k), B, size_t(k), tu);
        if (!st.ok()) return st;
        exec_copy(e, h, P + k, size_t(k));
        return ok_status();
    }
    limb *X = e.stack.take<limb>(size_t(middle_room(k))), *W = e.stack.take<limb>(size_t(k + 1));
    exec_copy(e, X, A, size_t(k));
    exec_zero(e, X + k, size_t(k));
    const status st = mulmid_fresh(e, W, X, size_t(2 * k), B, size_t(k), tu, X, size_t(middle_room(k)));
    if (!st.ok()) return st;
    if (W[k] == ~limb(0)) {
        int64_t i = 0;
        while (i < k && W[i] == ~limb(0)) ++i;
        if (i == k) {
            exec_zero(e, h, size_t(k));
            return ok_status();
        }
    }
    exec_copy(e, h, W + 1, size_t(k));
    return ok_status();
}

// inv's ladder, the seed first: ns[L] = k, ns[i - 1] = ceil((ns[i] + 2) / 2) (w = ns[i] - ns[i - 1] <= ns[i - 1] - 2),
// down to the first size the route gives the S kernel (fp_inline_max at the latest): ns[0], the seed. ty[i] the method
// of level i (ns[i - 1] -> ns[i]): `top` for the top level, the route at its size below (newton or newton_spec).
// Returns L.
int inv_ladder(int64_t k, fp_method top, const tuning &tu, int64_t *ns, fp_method *ty) noexcept {
    int64_t dn[inv_levels_max + 1];
    fp_method dt[inv_levels_max + 1];
    int c = 0;
    fp_method m = top;
    dn[c] = k, dt[c] = m, ++c;
    for (int64_t n = k;;) {
        n = (n + 3) / 2;
        m = n <= fp_inline_max ? fp_method::s_kernel : fp_route_method(fp_route_op::inv, n, tu);
        dn[c] = n, dt[c] = m, ++c;
        if (m == fp_method::s_kernel) break;
    }
    for (int i = 0; i < c; ++i) ns[i] = dn[c - 1 - i], ty[i] = dt[c - 1 - i];
    return c - 1;
}

// The S kernel's seed at n limbs, top-aligned at xn (grid e_top - n): its stripped top limb 0; a value of B^e_top
// (inv's short route) clamped to B^n - 1 (docs/proofs/fp-large.md §2.1).
void place_seed(limb *xn, int64_t n, const fxr &s, int64_t e_top) noexcept {
    if (s.e > e_top) {
        std::memset(xn, 0xff, size_t(n) * 8);
        return;
    }
    const int64_t m0 = fp::len(s.ns);
    SBN4_INVARIANT(s.e - m0 == e_top - n, "fp: the seed at its grid");
    if (m0 < n) std::memset(xn + m0, 0, size_t(n - m0) * 8);
}

// A level's products' quotes together: ok while each fits (bytes: the largest frame); insufficient once one does not
// (bytes: the largest of each one's frame or smallest step); any other failure at once.
struct quotes {
    status st = ok_status();
    uint64_t bytes = 0;
    bool hard = false;
    void add(const status &r, uint64_t frame) noexcept {
        if (hard) return;
        if (!r.ok() && r.c != code::insufficient) {
            st = r, hard = true;
            return;
        }
        bytes = std::max(bytes, r.ok() ? frame : r.needed);
        if (!r.ok()) st = r;
    }
};
quotes &add_mul(quotes &q, uint64_t an, uint64_t bn, bool square, const mul_limits &rest, const tuning &tu) noexcept {
    mul_plan mp{};
    const status r = mul_query(an, bn, square, rest, mp, tu);
    q.add(r, mp.frame_bytes);
    return q;
}
quotes &add_mulmid(quotes &q, uint64_t an, uint64_t bn, const mul_limits &rest, const tuning &tu, size_t spare_room = 0) noexcept {
    mulmid_plan mp{};
    const status r = mulmid_query(an, bn, rest, mp, tu, spare_room);
    q.add(r, mp.frame_bytes);
    return q;
}
// A later phase's quotes r on what `later` bytes of its buffers (taken after the earlier phase) leave: the phase needs
// both. lim: the limits the earlier phase had; later_limits: the phase's.
mul_limits later_limits(const mul_limits &lim, uint64_t later) noexcept {
    return {!lim.memory_bytes ? 0 : lim.memory_bytes > later ? lim.memory_bytes - later : 1, lim.threads};
}
void add_after(quotes &q, uint64_t later, const quotes &r, const mul_limits &lim) noexcept {
    if (r.hard) {
        q.add(r.st, 0);
        return;
    }
    const uint64_t need = later + r.bytes;
    q.add(r.st.ok() && !(lim.memory_bytes && need > lim.memory_bytes) ? ok_status() : insufficient(need, lim.memory_bytes), need);
}
quotes &add_high(quotes &q, int64_t kt, const mul_limits &rest, const tuning &tu) noexcept {
    fp_plan hp{};
    const status r = fp_mul_query_method(fp::mulshape{kt, kt, kt, false}, false, high_method(kt, tu), rest, hp, tu);
    q.add(r, hp.frame_bytes);
    return q;
}

// The ladder's own buffers in limbs, each one take: X (the levels below the top, top-aligned), A (the residual's
// operand: the divisor's window with a zero limb on top, or the exact product X b), F (the residual, w + 4 limbs). H
// (the correction, w + 2 limbs) is a level's own, taken around its high product (a stored-spectrum level has none).
struct inv_bufs {
    int64_t x, a, f, h;
};
inv_bufs inv_sizes(const int64_t *ns, int L, int64_t nb) noexcept {
    inv_bufs s{ns[L - 1], 0, 0, 0};
    for (int i = 1; i <= L; ++i) {
        const int64_t n = ns[i - 1], np = ns[i], w = np - n;
        s.a = std::max(s.a, nb <= n ? n + nb : np + 5);   // [b_K, 0] and two limbs: the middle product's spare
        s.f = std::max(s.f, w + 4);
        s.h = std::max(s.h, w + 2);
    }
    return s;
}
uint64_t inv_own_bytes(const inv_bufs &s) noexcept {
    return take_bytes(uint64_t(s.x) * 8) + take_bytes(uint64_t(s.a) * 8) + take_bytes(uint64_t(s.f) * 8);
}

// The shape the plain product's route measured best for these operands (its PQ16 ring or fold; false for another tier):
// the stored spectrum takes it where it runs every use. width: the team's ranks the route uses (a PQ16 team: 2, 4 or
// 8; 1 the caller alone).
unsigned pq16_ranks(unsigned w) noexcept { return w >= 8 ? 8 : w >= 4 ? 4 : w >= 2 ? 2 : 1; }
bool mulmid_route_shape(int64_t an, int64_t bn, unsigned threads, const tuning &tu, core::pq16_shape &s,
                        unsigned &width) noexcept {
    mulmid_plan mp;
    if (!mulmid_query(uint64_t(an), uint64_t(bn), mul_limits{0, threads}, mp, tu).ok()) return false;
    if (mp.tier != uint8_t(mulmid_tier::pq16_ring) && mp.tier != uint8_t(mulmid_tier::pq16_fold)) return false;
    s = plan_shape(mp.product);
    width = pq16_ranks(mp.product.width);
    return true;
}
bool mul_route_shape(int64_t an, int64_t bn, unsigned threads, const tuning &tu, core::pq16_shape &s,
                     unsigned &width) noexcept {
    mul_plan mp;
    if (!mul_query(uint64_t(an), uint64_t(bn), false, mul_limits{0, threads}, mp, tu).ok()) return false;
    if (mp.tier != uint8_t(mul_tier::pq16) && mp.tier != uint8_t(mul_tier::pq16_fold)) return false;
    s = plan_shape(mp);
    width = pq16_ranks(mp.width);
    return true;
}

// Where the middle product an x bn's route is NTT48's middle product: the stored short side's plan on its primes and
// ranks, on the route's layout (Flat, or Bailey's: teams only, from about 365K limbs on 16 ranks, 740K on 8, 976K on 4,
// 2.1M on 2). On Bailey's layout the stored spectrum was left out at first (2026-10-26: its extra pass over the A planes
// against the column work it saves, whole calls up to +12 % at 0.96-1.2M on 16 ranks); with the plain levels inv on 16
// ranks ran 1.16-1.25 times its time on 8 at 393K-524K. With it (2026-10-30, bench/runs/2026-10-30_divmt fpw4/fpw5.tsv,
// one process, 5 passes, against the plain levels): inv 0.86-0.91 at 393K-655K on 16 ranks, 0.96-1.05 above; 0.87-0.95
// on 8 ranks, 0.96-1.0 on 4; fdiv 0.95-1.07 on 16 (geomean 1.0), 0.93-1.03 on 8, 0.98-1.03 on 4.
// Bailey's layout only on 2 .. 8 ranks: its stored spectrum (the rows and their columns written back, read again by each
// tile) saved more than it cost there and lost on one rank and across the two CCDs (2026-11-03, bench/runs/2026-11-03_div,
// divisions without : with it: W8 at 4M limbs 62.7 : 56.9 ms, W4 at 2M 42.5 : 41.5; W16 at 8M 73.7 : 78.0, at 52M
// 479 : 506; one rank at 16M, past the tables, 1.242 : 1.255 s).
bool mulmid_route_ntt48(int64_t an, int64_t bn, unsigned threads, const tuning &tu, spectrum_plan &sp) noexcept {
    mulmid_plan mp;
    if (!mulmid_query(uint64_t(an), uint64_t(bn), mul_limits{0, threads}, mp, tu).ok()) return false;
    const bool bailey = mp.tier == uint8_t(mulmid_tier::ntt48_middle_bailey);
    if (!bailey && mp.tier != uint8_t(mulmid_tier::ntt48_middle)) return false;
    const unsigned w = mp.product.ntt.width > 1 ? mp.product.ntt.width : 1;
    if (bailey && (w < 2 || w > 8)) return false;
    return spectrum_query_ntt48_middle(uint64_t(an), uint64_t(bn), mp.product.ntt.np, w, bailey, sp).ok();
}

// A newton_spec level n -> n' (docs/proofs/fp-large.md §2.8): X_n's spectrum once for the residual window, the middle
// product of [b_K, 0] (K + 1 limbs, K = n' + 2) by X_n, and the correction X_n F_w (kt = w + 2 limbs of F). PQ16: the
// residual's route's shape and ranks (else, the caller alone, the query's), the correction linear (n + kt = K limbs),
// each directly or folded (plan/spectrum.hpp). NTT48 (the residual's route its Flat middle product): the correction as
// the same middle product of [F_w, 0^(K + 1 - kt)] by X_n (one plan for both, §2.8). It runs where the residual is the
// window (nb > n) and one of them admits it (on a team: the route's); else the level is newton's. sp: the plan.
bool inv_spec(int64_t n, int64_t np, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    if (nb <= n) return false;
    const int64_t K = np + 2, kt = np - n + 2;
    const spectrum_use uses[2] = {{uint64_t(K + 1), uint64_t(n), spectrum_mode::middle},
                                  {uint64_t(kt), uint64_t(n), spectrum_mode::linear}};
    core::pq16_shape s{};   // the residual's route's shape (and its ranks) first
    unsigned w = 1;
    if (mulmid_route_shape(K + 1, n, width, tu, s, w) && spectrum_query_on(s, uses, 2, sp, tu, w).ok()) return true;
    if (mulmid_route_ntt48(K + 1, n, width, tu, sp)) return true;
    return width <= 1 && spectrum_query(0, uses, 2, sp, tu).ok();   // a team: only where its route runs PQ16
}
// A middle product's window r (len limbs) of a value below B^(len - 1), c in [-1, 1]: all ones (the value 0 with c =
// -1) read as 0.
void window_floor(limb *r, int64_t len) noexcept {
    if (r[len - 1] == ~limb(0)) std::memset(r, 0, size_t(len) * 8);
}
// Its frame: the tables, the spectrum, the correction's product (K limbs; PQ16: in A, spent by then) and the forward's or
// an application's scratch (each one take; the window's middle use with A as its spare).
bool spec_product_in_a(const spectrum_plan &sp) noexcept { return sp.kind != uint8_t(spectrum_kind::ntt48); }
uint64_t spec_level_bytes(const spectrum_plan &sp, int64_t n, int64_t np, const tuning &tu) noexcept {
    const int64_t K = np + 2, kt = np - n + 2;
    const uint64_t uses = spec_product_in_a(sp)
                              ? std::max(spectrum_use_bytes(sp, {uint64_t(K + 1), uint64_t(n), spectrum_mode::middle}, size_t(K + 3), tu),
                                         spectrum_use_bytes(sp, {uint64_t(kt), uint64_t(n), spectrum_mode::linear}, 0, tu))
                              : take_bytes(uint64_t(K) * sizeof(limb)) + sp.apply_bytes;
    return sp.table_bytes + take_bytes(sp.spectrum_bytes) + std::max(uses, sp.forward_bytes);
}

// A level's products within `rest` (quotes: ok, insufficient or another failure; bytes as quotes::bytes).
status inv_level_quote(fp_method t, int64_t n, int64_t np, int64_t nb, unsigned width, const mul_limits &rest,
                       uint64_t &bytes, const tuning &tu) noexcept {
    spectrum_plan sp;
    if (t == fp_method::newton_spec && inv_spec(n, np, nb, width, sp, tu)) {
        bytes = spec_level_bytes(sp, n, np, tu);
        return rest.memory_bytes && bytes > rest.memory_bytes ? insufficient(bytes, rest.memory_bytes) : ok_status();
    }
    quotes q;
    if (nb <= n) add_mul(q, uint64_t(n), uint64_t(nb), false, rest, tu);
    else add_mulmid(q, uint64_t(np + 3), uint64_t(n), rest, tu, size_t(np + 5));   // A its spare
    const uint64_t hb = take_bytes(uint64_t(np - n + 2) * sizeof(limb));   // H, around the high product
    quotes r;
    add_high(r, np - n + 2, later_limits(rest, hb), tu);
    add_after(q, hb, r, rest);
    bytes = q.bytes;
    return q.st;
}

// -x mod B^n in place.
void negate(limb *x, int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i) x[i] = ~x[i];
    (void)core::add_1(x, size_t(n), 1);
}

// The residual from the window W = mulmid([b_K, 0], X) (len = w + 4 limbs): F = -signed(W) (docs/proofs/fp-large.md
// §2.2). |F| in place; returns F > 0 (x below 1 / b).
void negate_on(const exec &e, limb *x, int64_t n) noexcept;
bool residual_window(const exec &e, limb *W, int64_t len) noexcept {
    const bool pos = W[len - 1] >> 63;
    if (pos) negate_on(e, W, len);
    return pos;
}

// The exact residual (nb <= n): P = X b (n + nb limbs), E0 = -signed(P mod B^(nb+1)); |F| = |E0| B^(w + 3 - nb) in
// F[0 .. w + 4) (its low limbs cut when nb > w + 3). P's low limbs are overwritten. Returns E0 > 0.
bool residual_exact(limb *F, limb *P, int64_t nb, int64_t w) noexcept {
    const bool pos = P[nb] >> 63;
    if (pos) negate(P, nb + 1);
    const int64_t sh = w + 3 - nb;
    if (sh >= 0) {
        std::memset(F, 0, size_t(sh) * 8);
        std::memcpy(F + sh, P, size_t(nb + 1) * 8);
    } else {
        std::memcpy(F, P - sh, size_t(w + 4) * 8);
    }
    return pos;
}

// x' = X B^w + (pos ? H : -H): X in xp[w .. w + n), H w + 2 <= n limbs; positive overflow clamps to B^(w+n) - 1
// (1 / |b| <= B^e_top; docs/proofs/fp-large.md §2.4), no underflow (x' is near 1 / |b|).
// d[0 .. n) = ~s[0 .. n): on e's team as exec_copy (its first exec_copy_width ranks from exec_copy_min words).
struct not_job {
    limb *d;
    const limb *s;
    size_t n;
};
void not_part(void *p, unsigned rank, unsigned width) {
    const auto &j = *static_cast<const not_job *>(p);
    // (n / width rounded up: rounded down, a multiple of 8 left the last n % width limbs to nobody; 2026-11-03)
    const size_t chunk = ((j.n + width - 1) / width + 7) & ~size_t(7), begin = rank * chunk;
    for (size_t i = begin; i < j.n && i < begin + chunk; ++i) j.d[i] = ~j.s[i];
}
void not_copy(const exec &e, limb *d, const limb *s, size_t n) noexcept {
    const unsigned w = e.team.width < exec_copy_width ? e.team.width : exec_copy_width;
    not_job j{d, s, n};
    if (n < exec_copy_min || !e.team.t || w < 2) not_part(&j, 0, 1);
    else team_run(team_part(e.team, 0, w), not_part, &j);
}

// negate on e's team (the complement in place by parts, then the one's carry, which stops at its first limb that does
// not overflow): 26M limbs on the caller took 9 ms of a 16-rank division at 52M limbs (bench/runs/2026-11-03_div)
void negate_on(const exec &e, limb *x, int64_t n) noexcept {
    not_copy(e, x, x, size_t(n));   // (elementwise: in place)
    (void)core::add_1(x, size_t(n), 1);
}

void newton_update(const exec &e, limb *xp, int64_t n, int64_t w, const limb *H, bool pos) noexcept {
    if (pos) {
        exec_copy(e, xp, H, size_t(w));
        limb c = core::add_n(xp + w, xp + w, H + w, 2);
        c = core::add_1(xp + w + 2, size_t(n - 2), c);
        if (c) std::memset(xp, 0xff, size_t(w + n) * 8);
        return;
    }
    not_copy(e, xp, H, size_t(w));
    const limb borrow = 1 - core::add_1(xp, size_t(w), 1);   // -H mod B^w borrows unless its low limbs are zero
    limb b = core::sub_n(xp + w, xp + w, H + w, 2, borrow);
    b = core::sub_1(xp + w + 2, size_t(n - 2), b);
    SBN4_INVARIANT(!b, "fp inv: a Newton level stays positive");
    (void)b;
}

// The ladder (the fresh path and the plan's execution): its buffers from e.stack, the products' fresh paths on what
// they leave. insufficient (needed 0: the query has it) before z is written; else z, out = 1 / b at k limbs.
status inv_run(const exec &e, fxr &out, limb *z, const fx &b, int64_t k, fp_method top, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    int64_t ns[inv_levels_max + 1];
    fp_method ty[inv_levels_max + 1];
    const int L = inv_ladder(k, top, tu, ns, ty);
    const unsigned width = e.team.t ? e.team.width : 1;
    const int64_t nbf = fp::len(b.ns), nb = nbf < k + 2 ? nbf : k + 2, e_top = 1 - b.e;
    const limb *bd = b.d + (nbf - nb);   // the limbs the ladder reads: the top k + 2
    const inv_bufs sz = inv_sizes(ns, L, nb);
    if (e.stack.room(1) < inv_own_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *X = e.stack.take<limb>(size_t(sz.x)), *A = e.stack.take<limb>(size_t(sz.a));
    limb *F = e.stack.take<limb>(size_t(sz.f));
    // The seed: the S kernel at ns[0] limbs (grid e_top - ns[0]), top-aligned in X; its stripped top limb 0, its short
    // route's B^e_top clamped to B^n - 1.
    int64_t n = ns[0];
    limb *xn = X + (sz.x - n);
    place_seed(xn, n, sbn4_fp_inv(xn, &b, 64 * (e_top - n) + 2), e_top);
    for (int i = 1; i <= L; ++i) {
        const int64_t np = ns[i], w = np - n, K = np + 2, kt = w + 2;
        limb *xp = i == L ? z : X + (sz.x - np);   // the top level writes z (untouched until here)
        spectrum_plan sp;
        if (ty[i] == fp_method::newton_spec && inv_spec(n, np, nb, width, sp, tu)) {
            if (e.stack.room(1) < spec_level_bytes(sp, n, np, tu)) return insufficient(0, 0);
            frame_scope level(e.stack);
            const void *tab = spectrum_tables(sp, e.stack, e.team);
            void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
            limb *R = spec_product_in_a(sp) ? A : e.stack.take<limb>(size_t(K));   // A: spent when R is written
            spectrum_forward(sp, tab, e, spec, xn, size_t(n));
            if (nb >= K) {   // [b_K, 0] (b_K the top K limbs, zero-padded below a shorter b)
                exec_copy(e, A, bd + (nb - K), size_t(K));
            } else {
                exec_zero(e, A, size_t(K - nb));
                exec_copy(e, A + (K - nb), bd, size_t(nb));
            }
            A[K] = 0;
            spectrum_apply(sp, tab, e, F, A, size_t(K + 1), spec, xn, size_t(n), spectrum_mode::middle, tu, A,
                           size_t(K + 3));   // the window (A: its spare)
            const bool pos = residual_window(e, F, w + 4);
            const limb *Hk = R + n;   // H: the top kt limbs of X_n F_w
            if (sp.kind == uint8_t(spectrum_kind::ntt48)) {   // the same middle product: [F_w, 0^(K + 1 - kt)] X_n
                exec_copy(e, A, F + 2, size_t(kt));
                exec_zero(e, A + kt, size_t(K + 1 - kt));
                spectrum_apply(sp, tab, e, R, A, size_t(K + 1), spec, xn, size_t(n), spectrum_mode::middle, tu);
                window_floor(R, w + 4);   // floor(X_n F_w / B^(n-1)) + c: H its limbs [1, kt + 1)
                Hk = R + 1;
            } else {
                spectrum_apply(sp, tab, e, R, F + 2, size_t(kt), spec, xn, size_t(n), spectrum_mode::linear, tu);   // X_n F_w
            }
            if (i == L) exec_copy(e, z + w, xn, size_t(n));
            newton_update(e, xp, n, w, Hk, pos);
            xn = xp, n = np;
            continue;
        }
        bool pos;
        status st;
        if (nb <= n) {   // e exact: X b
            st = mul_call(e, A, xn, size_t(n), bd, size_t(nb), tu);
            if (!st.ok()) return st;
            pos = residual_exact(F, A, nb, w);
        } else {         // the window of [b_K, 0] X (b_K the top K limbs, zero-padded below a shorter b)
            if (nb >= K) {
                exec_copy(e, A, bd + (nb - K), size_t(K));
            } else {
                exec_zero(e, A, size_t(K - nb));
                exec_copy(e, A + (K - nb), bd, size_t(nb));
            }
            A[K] = 0;
            st = mulmid_fresh(e, F, A, size_t(K + 1), xn, size_t(n), tu, A, size_t(K + 3));   // A: its spare
            if (!st.ok()) return st;
            pos = residual_window(e, F, w + 4);
        }
        frame_scope correction(e.stack);
        limb *H = e.stack.take<limb>(size_t(kt));
        st = high_fresh(high_method(kt, tu), e, H, xn + (n - kt), F + 2, kt, tu);
        if (!st.ok()) return st;
        if (i == L) exec_copy(e, z + w, xn, size_t(n));
        newton_update(e, xp, n, w, H, pos);
        xn = xp, n = np;
    }
    int64_t zn = k, ze = e_top;
    if (!z[k - 1]) --zn, --ze;
    out = {ze, uint64_t(zn) | (b.ns & fp::sign_bit)};
    return ok_status();
}

}  // namespace

// ---- short divisors (fp_method::short_div; docs/proofs/fp-large.md §8) ----

// 1 / b = B^(nb - eb) / D (D: b's nb limbs): z = floor(B^(k + nb - 1) / D) at grid e_top - k, k limbs, the top one
// nonzero (D < B^nb); D = B^(nb - 1) is B^e_top exactly.
fxr fp_inv_short(limb *z, const fx &b, int64_t k) noexcept {
    const int64_t nb = fp::len(b.ns), e_top = 1 - b.e;
    const uint64_t sign = b.ns & fp::sign_bit;
    SBN4_REQUIRE(nb <= fp_short_limbs && k >= 1, "fp inv short: a short divisor");
    if (nb == 1 ? b.d[0] == 1 : b.d[1] == 1 && b.d[0] == 0) {
        z[0] = 1;
        return {e_top + 1, 1 | sign};
    }
    limb r[2] = {0, 0};
    r[nb - 1] = 1;   // the remainder in B^(nb - 1) < D, then k zero limbs
    core::div_short(z, r, nullptr, 0, size_t(k), b.d, size_t(nb));
    return {e_top, uint64_t(k) | sign};
}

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

status fp_inv_query_method(int64_t k, int64_t nb, fp_method m, const mul_limits &lim, fp_plan &p,
                           const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_inv, uint64_t(k), uint64_t(nb), unsigned(m), lim.memory_bytes, lim.threads, &tu);
    fp_plan q{};
    q.k = k;
    q.kb = nb < k + 2 ? nb : k + 2;
    q.threads = lim.threads ? lim.threads : 1;
    q.op = uint8_t(fp_route_op::inv);
    q.method = uint8_t(m);
    status u;
    u.c = code::unsupported;
    if (k <= 0) {   // zero: nothing runs
        q.kb = 0;
        q.method = uint8_t(fp_method::s_kernel);
        p = q;
        return ok_status();
    }
    if (m == fp_method::s_kernel || m == fp_method::short_div) {
        if (m == fp_method::s_kernel ? k > core::fp::div_max_limbs : nb > fp_short_limbs) return u;
        p = q;
        return ok_status();
    }
    if (m != fp_method::newton && m != fp_method::newton_spec) return u;
    int64_t ns[inv_levels_max + 1];
    fp_method ty[inv_levels_max + 1];
    const int L = inv_ladder(k, m, tu, ns, ty);
    const uint64_t own = inv_own_bytes(inv_sizes(ns, L, q.kb));
    // the products on what the buffers leave (at least 1 byte: 0 would mean no limit); below the buffers, or when a
    // level does not fit, needed = the buffers and every level's smallest step
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    uint64_t sub = 0;
    bool fit = !short_room;
    for (int i = 1; i <= L && fit; ++i) {
        uint64_t bytes = 0;
        const status r = inv_level_quote(ty[i], ns[i - 1], ns[i], q.kb, q.threads, rest, bytes, tu);
        if (r.c == code::insufficient) fit = false;
        else if (!r.ok()) return r;
        else sub = std::max(sub, bytes);
    }
    if (!fit) {
        uint64_t need = 0;
        for (int i = 1; i <= L; ++i) {
            uint64_t bytes = 0;
            const status r = inv_level_quote(ty[i], ns[i - 1], ns[i], q.kb, q.threads, mul_limits{1, lim.threads}, bytes, tu);
            if (!r.ok() && r.c != code::insufficient) return r;
            need = std::max(need, bytes);
        }
        return insufficient(own + need, lim.memory_bytes);
    }
    q.frame_bytes = own + sub;
    p = q;
    return ok_status();
}

status fp_inv_query(int64_t k, int64_t nb, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    fp_method m = nb <= fp_short_limbs && k >= fp_short_div_min ? fp_method::short_div : fp_route_method(fp_route_op::inv, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::div_max_limbs) m = fp_method::newton;
    return fp_inv_query_method(k, nb, m, lim, p, tu);
}

fxr fp_inv_execute(const fp_plan &p, const exec &e, limb *z, const fx &b, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_inv(z, &b, 64 * (1 - b.e - p.k) + 2);
    SBN4_REQUIRE(std::min<int64_t>(fp::len(b.ns), p.k + 2) == p.kb, "fp inv: b of the plan's limbs");
    if (fp_method(p.method) == fp_method::short_div) return fp_inv_short(z, b, p.k);
    fxr out{};
    const status st = inv_run(e, out, z, b, p.k, fp_method(p.method), tu);
    SBN4_INVARIANT(st.ok(), "fp inv: the ladder within the plan's quote");
    (void)st;
    return out;
}

status fp_inv_fresh(const exec &e, fxr &out, limb *z, const fx &b, int64_t leps, const tuning &tu) noexcept {
    const int64_t k = fp::inv_need(b, leps);
    if (k <= 0) {
        out = {0, 0};
        return ok_status();
    }
    if (fp::len(b.ns) <= fp_short_limbs && k >= fp_short_div_min) {
        out = fp_inv_short(z, b, k);
        return ok_status();
    }
    fp_method m = fp_route_method(fp_route_op::inv, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::div_max_limbs) m = fp_method::newton;
    if (m == fp_method::s_kernel) {
        out = sbn4_fp_inv(z, &b, leps);
        return ok_status();
    }
    const status st = inv_run(e, out, z, b, k, m, tu);
    if (st.ok() || st.c != code::insufficient) return st;
    // the frame's room did not hold the ladder: the query's status for it (needed: the smallest quote)
    fp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_inv_query_method(k, fp::len(b.ns), m,
                                         mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    SBN4_INVARIANT(!q.ok(), "fp inv: the fresh path fails only where the query does");
    return q;
}

// ---- rsqrt above the S tier: the ladder of Newton and Halley levels (fp_method::newton, halley; docs/proofs/fp-large.md
// §3, §6) ----

namespace {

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

// The ladder's own buffers in limbs (0: not taken): Y (the levels below the top, top-aligned), F (the residual: Newton
// n + 2, Halley n' - n + 6) and a level's work area, its parts at 64-byte offsets in two phases (the residual's buffers
// are spent when the correction's are written): first S (Y^2; a Newton level's zero-extended to its residual's long
// operand n + n' + 4) and after it P (an exact residual's product S x, 2n + nx, for x of at most n limbs) or XA (x's
// window: a Newton level's zero-padded below, n' + 3; a Halley level's with n + 2 zero limbs above, n' + n + 5); then
// Halley's C (4 F +- 3 F^2, len limbs) and after it Q (the residual's top squared and its triple), PF (Y x C's window)
// in Q's place once C is made, H (the correction) in C's place once PF is; a Newton level's H in S's place.
struct rsqrt_bufs {
    int64_t y, f, work;
};
constexpr int64_t up8(int64_t n) noexcept { return (n + 7) & ~int64_t(7); }   // a limb offset at 64 bytes
// A level's work parts: [0] S, [1] P or XA (after S), [2] C, [3] Q / PF (after C), [4] H.
struct rsqrt_parts {
    int64_t at[5], need;
};
rsqrt_parts rsqrt_parts_of(fp_method ty, int64_t n, int64_t np, int64_t nx) noexcept {
    const int64_t w = np - n, K = np + 3;
    rsqrt_parts r{};
    if (ty == fp_method::halley) {
        const int64_t len = K - n + 3, lt = len - n + 3, second = nx <= n ? 2 * n + nx : K + n + 4;   // XA: and a spare
        r.at[0] = 0, r.at[1] = up8(2 * n), r.at[2] = 0, r.at[3] = up8(len), r.at[4] = 0;   // H: w + 4 <= len
        r.need = std::max(r.at[1] + second, r.at[3] + std::max(2 * lt + 1, n + len - 1));
    } else {
        const int64_t sn = nx <= n ? 2 * n : n + np + 6, second = nx <= n ? 2 * n + nx : nx < K ? K : 0;   // S: a spare
        r.at[0] = 0, r.at[1] = up8(sn), r.at[2] = r.at[3] = 0, r.at[4] = 0;   // H: w + 2 <= sn
        r.need = r.at[1] + second;
        (void)w;
    }
    return r;
}
rsqrt_bufs rsqrt_sizes(const int64_t *ns, const fp_method *ty, int L, int64_t nx) noexcept {
    rsqrt_bufs b{ns[L - 1], 0, 0};
    for (int i = 1; i <= L; ++i) {
        const int64_t n = ns[i - 1], np = ns[i], K = np + 3;
        b.f = std::max(b.f, ty[i] == fp_method::halley ? K - n + 3 : n + 2);
        b.work = std::max(b.work, rsqrt_parts_of(ty[i], n, np, nx).need);
    }
    return b;
}
uint64_t opt_take(int64_t limbs) noexcept { return limbs ? take_bytes(uint64_t(limbs) * 8) : 0; }
uint64_t rsqrt_own_bytes(const rsqrt_bufs &b) noexcept { return opt_take(b.y) + opt_take(b.f) + opt_take(b.work); }
limb *opt_take(frame &f, int64_t limbs) noexcept { return limbs ? f.take<limb>(size_t(limbs)) : nullptr; }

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

// h = floor(h / 2) over n limbs.
void halve(limb *h, int64_t n) noexcept {
    for (int64_t i = 0; i + 1 < n; ++i) h[i] = (h[i] >> 1) | (h[i + 1] << 63);
    h[n - 1] >>= 1;
}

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

}  // namespace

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
        else sub = std::max(sub, bytes);
    }
    if (!fit) {
        uint64_t need = 0;
        for (int i = 1; i <= L; ++i) {
            uint64_t bytes = 0;
            const status r = rsqrt_level_quote(ty[i], ns[i - 1], ns[i], q.kb, mul_limits{1, lim.threads}, bytes, tu);
            if (!r.ok() && r.c != code::insufficient) return r;
            need = std::max(need, bytes);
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
    SBN4_REQUIRE(std::min<int64_t>(fp::len(x.ns), p.k + 3) == p.kb, "fp rsqrt: x of the plan's limbs");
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
// sub_from on e's team (a 26M-limb residual on the caller took 14 ms of a 16-rank division at 52M limbs,
// bench/runs/2026-11-03_div): the head below a (its zeros) and the tail above it on the caller, a's limbs by
// exec_rsub_on and the head's borrow carried into them (a - r and a borrow in: a borrow out of one of the two at most).
limb sub_from_on(const exec &e, limb *r, const limb *a, int64_t na, int64_t j0, int64_t len) noexcept {
    const int64_t i0 = std::clamp<int64_t>(-j0, 0, len), i1 = std::clamp<int64_t>(na - j0, i0, len);   // a: r[i0 .. i1)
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

// div's sizes: h = ceil((k + 3) / 2) (the reciprocal's and q0's limbs), K = k + 2 (b's window), kt = k + 3 - h; buffers
// Y, Q0 (h), A ([b_K, 0], K + 1, or the exact product q0 b, h + nb; then Q, k + 1: q at the guard limb), W (the
// residual, K - h + 2; also a's padded top), H (kt; none with y's spectrum: its products' buffer holds it).
struct div_bufs {
    int64_t h, kt, y, q0, a, w, hh, q;
};
div_bufs div_sizes(int64_t k, int64_t nb, bool spec = false) noexcept {   // A: [b_K, 0] and the middle product's spare
    const int64_t h = (k + 4) / 2, K = k + 2, kt = k + 3 - h;
    return {h, kt, h, h, std::max(nb <= h ? nb + h : K + 3, k + 1), K - h + 2, spec ? 0 : kt, 0};
}
// Y before the reciprocal (its result); the rest after it.
uint64_t div_first_bytes(const div_bufs &s) noexcept { return opt_take(s.y); }
uint64_t div_later_bytes(const div_bufs &s) noexcept {
    return opt_take(s.q0) + opt_take(s.a) + opt_take(s.w) + opt_take(s.hh) + opt_take(s.q);
}
uint64_t div_own_bytes(const div_bufs &s) noexcept { return div_first_bytes(s) + div_later_bytes(s); }
// km_spec (docs/proofs/fp-large.md §4.1, §5.1): y's (h limbs) stored spectrum for the two linear products y A (A: h limbs)
// and y R (R: kt limbs, each of kts), on the h x h product's route's shape (directly or folded) and ranks, else (the
// caller alone) the query's; false where none runs them (on a team: where the route is not PQ16).
bool km_spec_plan(int64_t h, const int64_t *kts, unsigned nkt, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    spectrum_use uses[3] = {{uint64_t(h), uint64_t(h), spectrum_mode::linear}, {}, {}};
    for (unsigned i = 0; i < nkt; ++i) uses[1 + i] = {uint64_t(kts[i]), uint64_t(h), spectrum_mode::linear};
    core::pq16_shape s{};   // the h x h product's route's shape (and its ranks) first
    unsigned w = 1;
    if (mul_route_shape(h, h, width, tu, s, w) && spectrum_query_on(s, uses, 1 + nkt, sp, tu, w).ok()) return true;
    // NTT48: both products as the middle product of a (2h + 1 limbs: the h-limb factor, zero above) by y
    if (mulmid_route_ntt48(2 * h + 1, h, width, tu, sp)) return true;
    return width <= 1 && spectrum_query(0, uses, 1 + nkt, sp, tu).ok();   // a team: only where its route runs PQ16
}
// The products' buffer: PQ16 the linear product (2h limbs); NTT48 the zero-extended factor (2h + 1) and the window (h + 2).
int64_t km_spec_limbs(const spectrum_plan &sp, int64_t h) noexcept {
    return sp.kind == uint8_t(spectrum_kind::ntt48) ? 3 * h + 3 : 2 * h;
}
// What the spectrum holds through the level (the tables and the spectrum, each one take), and the products' buffer,
// taken around each application (the residual's product runs in its place).
uint64_t spec_hold_bytes(const spectrum_plan &sp) noexcept { return sp.table_bytes + take_bytes(sp.spectrum_bytes); }
uint64_t spec_products_bytes(const spectrum_plan &sp, int64_t h) noexcept {
    return take_bytes(uint64_t(km_spec_limbs(sp, h)) * sizeof(limb));
}
// The level's need beyond the hold: the forward, an application with its products' buffer, or the residual's `bytes`.
uint64_t spec_level_need(const spectrum_plan &sp, int64_t h, uint64_t bytes) noexcept {
    return std::max(std::max(spec_products_bytes(sp, h) + sp.apply_bytes, sp.forward_bytes), bytes);
}
// Whether div / sqrt by m on `width` ranks hold y's spectrum (sp its plan).
bool div_spec(fp_method m, int64_t k, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    const div_bufs sz = div_sizes(k, nb);
    return m == fp_method::km_spec && km_spec_plan(sz.h, &sz.kt, 1, width, sp, tu);
}
// y times f (fn <= h limbs): the top limbs from h of the product (PQ16: the linear product's, RP + h; NTT48: the middle
// product of [f, 0^(2h + 1 - fn)] by y, its window's limbs from 1, the window floored). Returns them.
const limb *km_spec_top(const spectrum_plan &sp, const void *tab, const exec &e, limb *RP, const limb *f, int64_t fn,
                        const void *ys, const limb *Y, int64_t h, const tuning &tu) noexcept {
    if (sp.kind == uint8_t(spectrum_kind::ntt48)) {
        limb *Ap = RP, *Wn = RP + (2 * h + 1);
        exec_copy(e, Ap, f, size_t(fn));
        exec_zero(e, Ap + fn, size_t(2 * h + 1 - fn));
        spectrum_apply(sp, tab, e, Wn, Ap, size_t(2 * h + 1), ys, Y, size_t(h), spectrum_mode::middle, tu);
        window_floor(Wn, h + 2);
        return Wn + 1;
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
            exec_copy(e, A, bd + (nb - K), size_t(K));
        } else {
            exec_zero(e, A, size_t(K - nb));
            exec_copy(e, A + (K - nb), bd, size_t(nb));
        }
        A[K] = 0;
        st = mulmid_fresh(e, W, A, size_t(K + 1), Q0, size_t(h), tu, A, size_t(sz.a));   // A: its spare (then Q)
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

// sqrt's sizes: h = ceil((k + 5) / 2) (the inverse root's and s0's limbs), L = h + 3 (the residual's window), kt =
// k + 2 + c0 - h (c0 = ex + 2 e_top_r: 1 for odd exponents, 2 for even; the buffers for 2); Y, S0 (h), P (S0^2, 2h; also
// x's padded top; then Q, k + 2 <= 2h: s at the guard limb, a zero top limb for c0 = 1), W (L), H (kt; none with y's
// spectrum: its products' buffer holds it).
struct sqrt_bufs {
    int64_t h, y, s0, p, w, hh, q;
};
sqrt_bufs sqrt_sizes(int64_t k, bool spec = false) noexcept {
    const int64_t h = (k + 6) / 2;
    return {h, h, h, 2 * h, h + 3, spec ? 0 : k + 4 - h, 0};
}
// Y before the inverse root (its result); the rest after it.
uint64_t sqrt_first_bytes(const sqrt_bufs &s) noexcept { return opt_take(s.y); }
uint64_t sqrt_later_bytes(const sqrt_bufs &s) noexcept {
    return opt_take(s.s0) + opt_take(s.p) + opt_take(s.w) + opt_take(s.hh) + opt_take(s.q);
}
uint64_t sqrt_own_bytes(const sqrt_bufs &s) noexcept { return sqrt_first_bytes(s) + sqrt_later_bytes(s); }
bool sqrt_spec(fp_method m, int64_t k, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    const int64_t h = sqrt_sizes(k).h, kts[2] = {k + 3 - h, k + 4 - h};   // kt for odd and even exponents
    return m == fp_method::km_spec && km_spec_plan(h, kts, 2, width, sp, tu);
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

// km_root (docs/proofs/fp-large.md §7), 512 < k <= fp_sqrt_root_max: s0 = the block root at h0 = 512 limbs (grid
// e_s - h0), y = 1/s0 at hy = k + 5 - h0 limbs (grid e_r - hy), the residual's window [p0, p0 + L) of s0^2 (p0 = 2 h0 - k -
// 4, L = hy + 1) by the middle product of [0^(k+3-h0), S0, 0, 0] (k + 5 limbs) by S0, minus x's limbs there; t = y r / 2
// = floor(Y |R| / B^(hy + 2)) / 2 at grid L2 - 1; s = S0 B^w +- t (w = k + 1 - h0), z its top k limbs. Buffers: S0 (h0),
// Y (hy), A (k + 5), W (L), PR (2 hy + 1: Y |R|), Q (k + 1).
struct sqrt_ext_bufs {
    int64_t s0, y, a, w, pr, q;
};
sqrt_ext_bufs sqrt_ext_sizes(int64_t k) noexcept {
    const int64_t h0 = fp_sqrt_root_seed, hy = k + 5 - h0;
    return {h0, hy, k + 7, hy + 1, 2 * hy + 1, k + 1};   // A: and the middle product's spare
}
uint64_t sqrt_ext_own_bytes(const sqrt_ext_bufs &s) noexcept {
    return opt_take(s.s0) + opt_take(s.y) + opt_take(s.a) + opt_take(s.w) + opt_take(s.pr) + opt_take(s.q);
}
status sqrt_ext_quote(int64_t k, const mul_limits &rest, uint64_t &bytes, const tuning &tu) noexcept {
    const int64_t h0 = fp_sqrt_root_seed, hy = k + 5 - h0;
    quotes q;
    add_mulmid(q, uint64_t(k + 5), uint64_t(h0), rest, tu, size_t(k + 7));   // A its spare
    add_mul(q, uint64_t(hy + 1), uint64_t(hy), false, rest, tu);
    bytes = q.bytes;
    return q.st;
}
status sqrt_ext_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const int64_t nxf = fp::len(x.ns), e_s = (x.e + 1) >> 1, e_r = (2 - x.e) >> 1, c0 = x.e + 2 * e_r;
    const int64_t h0 = fp_sqrt_root_seed, hy = k + 5 - h0, L = hy + 1, w = k + 1 - h0, sa = k + 3 - h0;
    const sqrt_ext_bufs sz = sqrt_ext_sizes(k);
    if (e.stack.room(1) < sqrt_ext_own_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *S0 = opt_take(e.stack, sz.s0), *Y = opt_take(e.stack, sz.y), *A = opt_take(e.stack, sz.a);
    limb *W = opt_take(e.stack, sz.w), *PR = opt_take(e.stack, sz.pr), *Q = opt_take(e.stack, sz.q);
    const fxr s = sbn4_fp_sqrt(S0, &x, 64 * (e_s - h0) + 2);   // s0: h0 limbs at e_s, top limb nonzero
    SBN4_INVARIANT(s.e == e_s && fp::len(s.ns) == h0, "fp sqrt: the root seed's limbs");
    const fx s0{S0, s.e, s.ns};
    place_seed(Y, hy, sbn4_fp_inv(Y, &s0, 64 * (e_r - hy) + 2), e_r);   // 1/s0 <= B^(1 - e_s) = B^e_r
    // the window of s0^2 at [p0, p0 + L) (p0 = 2 h0 - k - 4): the middle product of S0 B^sa by S0
    exec_zero(e, A, size_t(sa));
    exec_copy(e, A + sa, S0, size_t(h0));
    A[sa + h0] = A[sa + h0 + 1] = 0;
    status st = mulmid_fresh(e, W, A, size_t(k + 5), S0, size_t(h0), tu, A, size_t(k + 7));   // A: its spare
    if (!st.ok()) return st;
    // r = x - s0^2 there: x's limbs from nx - k - 2 - c0 (x at s0^2's grid is x B^(2 h0 + c0 - 2 - nx)), signed
    (void)sub_from_on(e, W, x.d, nxf, nxf - k - 2 - c0, L);
    const bool pos = !(W[L - 1] >> 63);
    if (!pos) negate_on(e, W, L);
    // t = floor(Y |R| / B^(hy + 2)) / 2, w + 2 limbs
    st = mul_call(e, PR, W, size_t(L), Y, size_t(hy), tu);
    if (!st.ok()) return st;
    limb *T = PR + (hy + 2);   // 2 hy + 1 - (hy + 2) = hy - 1 = w + 3 limbs, the top one zero
    SBN4_CHECKED_INVARIANT(!T[w + 2], "fp sqrt: the extension's correction within w + 2 limbs");
    halve(T, w + 3);
    exec_copy(e, Q + w, S0, size_t(h0));
    newton_update(e, Q, h0, w, T, pos);
    exec_copy(e, z, Q + 1, size_t(k));
    int64_t zn = k, ze = e_s;
    while (zn && !z[zn - 1]) --zn, --ze;
    out = zn ? fxr{ze, uint64_t(zn)} : fxr{0, 0};
    return ok_status();
}

// The km query of either operation: own buffers, then the products (and the half-size inverse) on what they leave.
// ---- sqrt of a short x (fp_method::short_root; docs/proofs/fp-large.md §8) ----

// y's k + 2 limbs and the product x y's k + 2 + nx.
uint64_t sqrt_short_own_bytes(int64_t k, int64_t nx) noexcept {
    return take_bytes(uint64_t(k + 2) * sizeof(limb)) + take_bytes(uint64_t(k + 2 + nx) * sizeof(limb));
}

// y = 1 / sqrt(x) at k + 2 limbs (grid L2y = floor((2 - ex) / 2) - k - 2) by rsqrt's route, then z = floor(x y / B^drop)
// at grid L2 = ceil(ex / 2) - k: drop = nx + 1 (+ 1 for an odd ex) limbs of the exact product, at most k limbs left.
status sqrt_short_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const int64_t nx = fp::len(x.ns), ky = k + 2, L2 = ((x.e + 1) >> 1) - k, L2y = ((2 - x.e) >> 1) - ky;
    if (e.stack.room(1) < sqrt_short_own_bytes(k, nx)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *Y = e.stack.take<limb>(size_t(ky)), *P = e.stack.take<limb>(size_t(ky + nx));
    fxr y;
    const status st = fp_rsqrt_fresh(e, y, Y, x, 64 * L2y + 2, tu);
    if (!st.ok()) return st;
    const int64_t ny = fp::len(y.ns), drop = L2 - (x.e - nx + y.e - ny);
    P[ny] = core::mul_1(P, Y, size_t(ny), x.d[0]);
    if (nx == 2) P[ny + 1] = sbn4_addmul_1(P + 1, Y, long(ny), x.d[1]);
    int64_t zn = nx + ny - drop;
    while (zn > 0 && !P[drop + zn - 1]) --zn;
    SBN4_CHECKED_INVARIANT(drop >= 0 && zn <= k, "fp sqrt short: x y within k limbs at grid L2");
    exec_copy(e, z, P + drop, size_t(zn));
    out = {L2 + zn, uint64_t(zn)};
    return ok_status();
}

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
    SBN4_REQUIRE(std::min<int64_t>(fp::len(b.ns), p.k + 2) == p.kb, "fp div: b of the plan's limbs");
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
    return fp_sqrt_query_method(k, nx, m, lim, p, tu);
}

fxr fp_sqrt_execute(const fp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_sqrt(z, &x, 64 * (((x.e + 1) >> 1) - p.k) + 2);
    SBN4_REQUIRE(std::min<int64_t>(fp::len(x.ns), (p.k + 6) / 2 + 3) == p.kb, "fp sqrt: x of the plan's limbs");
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
        s.q2 = std::max(s.q2, 2 * n);
        s.q3 = std::max(s.q3, n + np + 3);
        s.r = std::max(s.r, np + 5);
        s.d = std::max(s.d, np - n + 5);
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
                q.add(fp_mul_query(fp::mulshape{np + 3, std::min(m2, np + 3), n, true}, false, rest, b, tu), b.frame_bytes);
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
    } else if (d.method == fp_method::km || d.method == fp_method::km_root || d.method == fp_method::km_spec) {
        // the residual's product; km_spec: whether y's spectrum runs (its hold left out of the residual's limits)
        if (p.op == uint8_t(fp_route_op::div)) {
            spectrum_plan sp;
            const bool spec = div_spec(fp_method(d.method), p.k, p.kb, p.threads, sp, tu);
            const div_bufs sz = div_sizes(p.k, p.kb, spec);
            d.spectra = spec ? sp.kind : 0;
            const uint64_t own2 = div_own_bytes(sz) + (spec ? spec_hold_bytes(sp) : 0);
            const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
            if (p.kb <= sz.h) {
                mul_plan mp;
                if (mul_query(uint64_t(sz.h), uint64_t(p.kb), false, rest2, mp, tu).ok()) d.product = mul_describe(mp);
            } else {
                mulmid_plan mp;
                if (mulmid_query(uint64_t(p.k + 3), uint64_t(sz.h), rest2, mp, tu).ok()) {
                    const mulmid_info mi = mulmid_describe(mp);
                    d.product = mi.product;
                    d.c_min = mi.c_min, d.c_max = mi.c_max;
                }
            }
        } else if (d.method == fp_method::km_root) {
            const uint64_t own2 = sqrt_ext_own_bytes(sqrt_ext_sizes(p.k));
            const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
            mulmid_plan mp;
            if (mulmid_query(uint64_t(p.k + 5), uint64_t(fp_sqrt_root_seed), rest2, mp, tu).ok()) {
                const mulmid_info mi = mulmid_describe(mp);
                d.product = mi.product;
                d.c_min = mi.c_min, d.c_max = mi.c_max;
            }
        } else {
            spectrum_plan sp;
            const bool spec = sqrt_spec(fp_method(d.method), p.k, p.threads, sp, tu);
            const sqrt_bufs sz = sqrt_sizes(p.k, spec);
            d.spectra = spec ? sp.kind : 0;
            const uint64_t own2 = sqrt_own_bytes(sz) + (spec ? spec_hold_bytes(sp) : 0);
            const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
            mul_plan mp;
            if (mul_query(uint64_t(sz.h), uint64_t(sz.h), true, rest2, mp, tu).ok()) d.product = mul_describe(mp);
        }
    } else if ((d.method == fp_method::newton || d.method == fp_method::halley) && p.op == uint8_t(fp_route_op::rsqrt)) {
        // the top level's residual
        int64_t ns[inv_levels_max + 1];
        fp_method ty[inv_levels_max + 1];
        const int L = rsqrt_ladder(p.k, d.method, tu, ns, ty);
        const uint64_t own2 = rsqrt_own_bytes(rsqrt_sizes(ns, ty, L, p.kb));
        const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
        const int64_t n = ns[L - 1];
        const bool hl = d.method == fp_method::halley;
        if (p.kb <= n) {
            mul_plan mp;
            if (mul_query(uint64_t(2 * n), uint64_t(p.kb), false, rest2, mp, tu).ok()) d.product = mul_describe(mp);
        } else {
            mulmid_plan mp;
            if (mulmid_query(uint64_t(hl ? p.k + 3 + n + 2 : n + p.k + 4), uint64_t(hl ? 2 * n : p.k + 3), rest2, mp, tu).ok()) {
                const mulmid_info mi = mulmid_describe(mp);
                d.product = mi.product;
                d.c_min = mi.c_min, d.c_max = mi.c_max;
            }
        }
    } else if (d.method == fp_method::newton || d.method == fp_method::newton_spec) {   // inv: the top level's residual
        int64_t ns[inv_levels_max + 1];
        fp_method ty[inv_levels_max + 1];
        const int L = inv_ladder(p.k, d.method, tu, ns, ty);
        const uint64_t own2 = inv_own_bytes(inv_sizes(ns, L, p.kb));
        const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
        const int64_t n = ns[L - 1];
        spectrum_plan sp;
        if (d.method == fp_method::newton_spec && inv_spec(n, p.k, p.kb, p.threads, sp, tu)) {
            d.product = spectrum_describe(sp);
            d.c_min = 0, d.c_max = 1;
            d.spectra = sp.kind;
        } else if (p.kb <= n) {
            mul_plan mp;
            if (mul_query(uint64_t(n), uint64_t(p.kb), false, rest2, mp, tu).ok()) d.product = mul_describe(mp);
        } else {
            mulmid_plan mp;
            if (mulmid_query(uint64_t(p.k + 3), uint64_t(n), rest2, mp, tu).ok()) {
                const mulmid_info mi = mulmid_describe(mp);
                d.product = mi.product;
                d.c_min = mi.c_min, d.c_max = mi.c_max;
            }
        }
    } else if (d.method == fp_method::short_div) {   // no product: the linear division
        d.product.algorithm = mul_algorithm::basecase;
        d.product.width = 1;
    } else if (d.method == fp_method::short_root) {   // the rsqrt's plan at k + 2
        const uint64_t own2 = sqrt_short_own_bytes(p.k, p.kb);
        fp_plan rp;
        if (fp_rsqrt_query(p.k + 2, p.kb, mul_limits{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads}, rp, tu).ok())
            d.product = fp_describe(rp, tu).product;
    } else {
        d.product.algorithm = mul_algorithm::u52;
        d.product.width = 1;
    }
    return d;
}

}  // namespace sbn4::plan
