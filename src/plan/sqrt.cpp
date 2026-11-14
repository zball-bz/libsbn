// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer square root by fsqrt_residue (plan/sqrt.hpp, docs/design/sqrt.md).
#include "plan/sqrt.hpp"
#include "common/query_count.hpp"
#include "plan/fp.hpp"
#include "core/u52/u52.hpp"
#include "plan/fold.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
using fp::fx;
using fp::fxr;
using u128 = unsigned __int128;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}
status unsupported() noexcept {
    status u;
    u.c = code::unsupported;
    return u;
}

// s = floor(sqrt(x)) and r = x - s^2 = r1 B + r0 (r1 <= 1), x = x1 B + x0. The double root is within 1 of sqrt(x) below B,
// within 2^12 above; there one Newton step: floor((s + floor(x / s)) / 2) >= floor(sqrt(x)) for every s >= 1, and below
// sqrt(x) + e^2 / (2 s) < sqrt(x) + 1 for e <= 2^12, s >= 2^32. Then at most two steps down or up.
limb root_word(limb x1, limb x0, limb &r1, limb &r0) noexcept {
    const u128 x = u128(x1) << 64 | x0;
    limb s;
    if (!x1) {
        s = limb(std::sqrt(double(x0)));
    } else {
        const double d = std::sqrt(double(x1) * 0x1p64 + double(x0));
        s = d >= 0x1p64 ? ~limb(0) : limb(d);
        const u128 t = (u128(s) + x / s) >> 1;
        s = t >> 64 ? ~limb(0) : limb(t);
    }
    while (u128(s) * s > x) --s;
    while (s != ~limb(0) && u128(s + 1) * (s + 1) <= x) ++s;
    const u128 r = x - u128(s) * s;
    r1 = limb(r >> 64), r0 = limb(r);
    return s;
}

// s = floor(sqrt(a)) of 2 limbs and r = a - s^2 of 3 (r <= 2 s), a = a[0 .. n), n = 3 or 4, its top limb nonzero: one step
// of Zimmermann's Karatsuba square root (P. Zimmermann, "Karatsuba Square Root", INRIA RR-3805, 1999; own code) on
// A = a 4^c, c the largest with A < B^4 (its top limb at least B / 4): the top half's word root s1 (at least B / 2) and
// remainder r1, q = floor((r1 B + A1) / (2 s1)) <= B, S = s1 B + q: floor(sqrt(A)) is S or S - 1 (q = B: s1 B + B - 1,
// as floor(sqrt(A)) < (s1 + 1) B). floor(sqrt(a)) = floor(sqrt(A)) >> c is then t = S >> c or t - 1, settled by a - t^2.
void root_two(limb *s, limb *r, const limb *a, size_t n) noexcept {
    const limb w[4] = {a[0], a[1], a[2], n == 4 ? a[3] : 0};
    const unsigned z = w[3] ? unsigned(__builtin_clzll(w[3])) : 64 + unsigned(__builtin_clzll(w[2]));
    const unsigned c = z / 2, q0 = 2 * c / 64, b = 2 * c % 64;
    auto top = [&](unsigned i) {   // limb i of A = a << 2c (i >= 1)
        const limb hi = i >= q0 ? w[i - q0] : 0, lo = i >= q0 + 1 ? w[i - q0 - 1] : 0;
        return b ? hi << b | lo >> (64 - b) : hi;
    };
    limb r1h, r1l;
    const limb s1 = root_word(top(3), top(2), r1h, r1l);
    const limb nh = r1h << 63 | r1l >> 1, nl = r1l << 63 | top(1) >> 1;   // floor((r1 B + A1) / 2) < 2^128
    const limb q = nh >= s1 ? ~limb(0) : limb((u128(nh) << 64 | nl) / s1);
    const u128 t = (u128(s1) << 64 | q) >> c;
    limb T[2] = {limb(t), limb(t >> 64)}, P[4], R[4];
    P[2] = core::mul_1(P, T, 2, T[0]);
    P[3] = core::addmul_1(P + 1, T, 2, T[1]);
    if (core::sub_n(R, w, P, 4)) {   // t - 1, r + 2 (t - 1) + 1
        (void)core::sub_1(T, 2, 1);
        limb D[3];
        D[2] = core::add_n(D, T, T, 2);
        (void)core::add_1(D, 3, 1);
        (void)core::add_n(R, R, D, 3);
    }
    s[0] = T[0], s[1] = T[1];
    if (r) r[0] = R[0], r[1] = R[1], r[2] = R[2];
}

// The root and remainder from the verdict and X = (a - sc^2) mod M (sc of sn = m + 1 limbs, its top limb the nearest
// integer's carry): certain, or X <= M / 2 (the top bit clear), r = X; else the nearest integer was one too large: sc - 1
// and r = X + 2 sc - 1 - M, that is (X + 2 sc - 1) mod B^sn (low, M = B^L) or (X + 2 sc) mod B^sn (a ring, M = B^L - 1):
// r <= 2 s < B^sn, and B^sn divides B^L. r of sn limbs, or null (the root only).
void settle_root(const exec &e, limb *sc, size_t sn, limb *r, const limb *X, size_t L, bool certain,
                 residue_kind kind) noexcept {
    if (certain || !(X[L - 1] >> 63)) {
        if (r) exec_copy(e, r, X, sn);
        return;
    }
    if (r) {
        (void)core::add_n(r, X, sc, sn);
        (void)core::add_n(r, r, sc, sn);
        if (kind == residue_kind::low) (void)core::sub_1(r, sn, 1);
    }
    (void)core::sub_1(sc, sn, 1);
}

// The residue's plan (plan/residue.hpp, plan/sqrt.hpp's rule) for the square of sn = m + 1 limbs.
void residue_plan_for(sqrt_plan &p, const tuning &tu, int force) noexcept {
    const size_t sn = (size_t(p.na) + 1) / 2 + 1;
    residue_low(p.res, sn);
    if (force == 0 || (force < 0 && sn < sqrt_ring_min)) return;
    if (residue_ring(p.res, sn, sn, tu, true)) return;
    if (sn < sqrt_ntt48_ring_min) return;
    (void)residue_ntt48_ring(p.res, sn, sn, true, p.threads);
}

// single: Z (m + 1), Qe (m + 2), then the fp root (its route's frame above the S kernel's inline range) or, after it, X
// (L), the ring's hold and the larger of its forward and the residue step; exact takes no residue.
status single_quote(sqrt_plan &p, const tuning &tu, int force, status *beyond) noexcept {
    const size_t na = size_t(p.na), m = (na + 1) / 2, sn = m + 1;
    const int64_t k = int64_t(m) + 1;
    uint64_t fpb = 0;
    if (k > fp_inline_max) {
        fp_plan fpp{};
        const status st = fp_sqrt_query(k, int64_t(na), mul_limits{0, p.threads}, fpp, tu);
        if (!st.ok()) return st;
        fpb = fpp.frame_bytes;
    }
    uint64_t res = 0;
    if (root_want(p.want) == root_want::exact) {
        residue_low(p.res, sn);
    } else {
        residue_plan_for(p, tu, force);
        const mul_rule rule{&tu, p.threads, false, false, beyond};
        res = limbs_bytes(residue_limbs(p.res)) + residue_hold_bytes(p.res) +
              std::max<uint64_t>(residue_prepare_bytes(p.res), residue_step_bytes(p.res, sn, sn, rule, true));
    }
    p.frame_bytes = limbs_bytes(m + 2) + std::max(fpb, res);   // Qe: the fp root's sn limbs at grid -1, in place
    return ok_status();
}

void run_word(const sqrt_plan &p, limb *s, limb *r, const limb *a) noexcept {
    if (p.na > 2) return root_two(s, r, a, size_t(p.na));
    limb r1, r0;
    s[0] = root_word(p.na == 2 ? a[1] : 0, a[0], r1, r0);
    if (r) r[0] = r0, r[1] = r1;
}

void run_single(const sqrt_plan &p, const exec &e, limb *s, limb *r, const limb *a, const tuning &tu) noexcept {
    const size_t na = size_t(p.na), m = (na + 1) / 2, sn = m + 1;
    const root_want want = root_want(p.want);
    frame_scope scope(e.stack);
    limb *Qe = e.stack.take<limb>(m + 2);   // the fp root's sn limbs at grid -1, a zero limb above
    fxr o{};
    const status st = fp_sqrt_call(e, o, Qe, fx{a, int64_t(na), uint64_t(na)}, guard_leps, tu);
    SBN4_INVARIANT(st.ok(), "sqrt single: the fp root within the plan's quote");
    (void)st;
    grid_in_place(e, Qe, m + 2, o, -1);
    const bool certain = guard_settle(Qe, m);
    limb *sc = Qe + 1;   // sn limbs: the nearest integer is B^m for sqrt(a) within guard_margin / B below it
    if (want == root_want::exact || (want == root_want::root && certain)) {
        exec_copy(e, s, sc, m);
        return;
    }
    limb *X = e.stack.take<limb>(size_t(residue_limbs(p.res)));
    const residue_engine eng = residue_prepare(p.res, e, sc, sn);
    residue_of(eng, e, X, a, na, sc, sn, sc, sn, mul_rule{&tu, p.threads, false}, tu);
    settle_root(e, sc, sn, r, X, eng.L, certain, eng.kind);
    exec_copy(e, s, sc, m);
}

// The one-call root without a frame (sqrt_small_max: the S kernel's root inline): the residue's square mod B^(m + 1) by
// the basecase square's kernel to sqrt_small_fixed limbs (ab.py, paired layouts: sqrtrem 0.86-0.88 at 5 and 6 limbs, 0.96
// at 7 and 8, even at 9..14), the u52 low product to sqrt_small_u52 limbs, above by plan::mullo's table on a frame of sqrt_small_frame bytes on the
// machine stack (2686 at most with the default table; the u52 product where a table needs more). Probe small (pinned
// clock): the table's Mulders 1.13x slower than u52 at 97 limbs, 0.94 at 200; through plan::mullo +8..15 ns below 64.
// a of n limbs, 3 <= n, its top limb nonzero.
constexpr size_t sqrt_small_fixed = 5, sqrt_small_u52 = 160, sqrt_small_frame = 4096;
void run_small(limb *s, limb *r, const limb *a, size_t n, root_want want, const tuning &tu) noexcept {
    const size_t m = (n + 1) / 2, sn = m + 1;
    limb Z[sqrt_small_max / 2 + 1], Qe[sqrt_small_max / 2 + 2], X[sqrt_small_max / 2 + 1];
    const fx x{a, int64_t(n), uint64_t(n)};
    const fxr o = sbn4_fp_sqrt(Z, &x, guard_leps);
    grid_limbs(Qe, m + 2, Z, o, -1);
    const bool certain = guard_settle(Qe, m);
    limb *sc = Qe + 1;
    if (want == root_want::exact || (want == root_want::root && certain)) {
        std::memcpy(s, sc, m * sizeof(limb));
        return;
    }
    const mul_rule rule{&tu, 1, false};
    if (sn <= sqrt_small_fixed) {
        limb P[2 * sqrt_small_fixed];
        core::sqr_fixed[sn - 1](P, sc);
        std::memcpy(Z, P, sn * sizeof(limb));
    } else if (sn > sqrt_small_u52 && mullo_need(sn, sn, sn, true, rule).frame <= sqrt_small_frame) {
        alignas(64) unsigned char room[sqrt_small_frame];
        frame f(room, sizeof room);
        mullo(exec{f}, Z, sc, sn, sc, sn, sn, true, rule);
        SBN4_FRAME_RETIRED(f);
    } else {
        core::mullo_u52(Z, sc, sc, sn);
    }
    // n <= 2 m < 2 sn: a has at least sn limbs from n >= 3 on
    (void)core::sub_n(X, a, Z, sn);
    frame none;
    settle_root(exec{none}, sc, sn, r, X, sn, certain, residue_kind::low);
    std::memcpy(s, sc, m * sizeof(limb));
}

}  // namespace

sqrt_method sqrt_method_for(size_t na) noexcept { return na <= sqrt_word_max ? sqrt_method::word : sqrt_method::single; }

status sqrt_query_method(size_t na, root_want want, sqrt_method m, const mul_limits &lim, sqrt_plan &out,
                         const tuning &tu, int residue) noexcept {
    SBN4_COUNT_QUERY_KEY(sqrt, na, unsigned(want), unsigned(m), lim.memory_bytes, lim.threads, &tu, uint64_t(int64_t(residue)));
    SBN4_REQUIRE(na >= 1, "sqrt query: na >= 1");
    sqrt_plan p{};
    p.na = na;
    p.threads = lim.threads ? lim.threads : 1;
    p.method = uint8_t(m);
    p.want = uint8_t(want);
    status st = ok_status(), beyond = ok_status();   // beyond: an inner product past the L tier (mul_rule)
    switch (m) {
    case sqrt_method::word:
        if (na > sqrt_word_max) return unsupported();
        break;
    case sqrt_method::single:
        st = single_quote(p, tu, residue, &beyond);
        break;
    }
    if (!st.ok()) return st;
    if (!beyond.ok()) return beyond;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status sqrt_query(size_t na, root_want want, const mul_limits &lim, sqrt_plan &p, const tuning &tu) noexcept {
    return sqrt_query_method(na, want, sqrt_method_for(na), lim, p, tu);
}

// Contract 01: s (m = ceil(na / 2) limbs) and r (m + 1, when given) overlap neither each other nor a (the checked
// build's test; inline: unused in release builds).
inline bool sqrt_apart(const limb *s, const limb *r, const limb *a, size_t na) noexcept {
    const size_t m = (na + 1) / 2, rn = r ? m + 1 : 0;
    return disjoint_limbs(s, m, a, na) && disjoint_limbs(r, rn, a, na) && disjoint_limbs(s, m, r, rn);
}

void sqrt_execute(const sqrt_plan &p, const exec &e, limb *s, limb *r, const limb *a, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    SBN4_REQUIRE(a[p.na - 1] != 0, "sqrt execute: a's top limb nonzero");
    SBN4_REQUIRE(sqrt_apart(s, r, a, size_t(p.na)), "sqrt execute: s and r overlap neither each other nor a");
    SBN4_REQUIRE(r || root_want(p.want) != root_want::remainder, "sqrt execute: r for the remainder");
    switch (sqrt_method(p.method)) {
    case sqrt_method::word:
        return run_word(p, s, r, a);
    case sqrt_method::single:
        return run_single(p, e, s, r, a, tu);
    }
}

status fsqrt_residue(const exec &e, limb *s, limb *r, const limb *a, size_t na, root_want want, const tuning &tu) noexcept {
    SBN4_REQUIRE(na >= 1, "fsqrt_residue: na >= 1");
    SBN4_REQUIRE(r || want != root_want::remainder, "fsqrt_residue: r for the remainder");
    SBN4_REQUIRE(sqrt_apart(s, r, a, na), "fsqrt_residue: s and r overlap neither each other nor a");
    const size_t m = (na + 1) / 2;
    size_t n = na;
    while (n && !a[n - 1]) --n;
    size_t w = 1;   // the root's limbs written
    if (n <= 2) {
        limb r1 = 0, r0 = 0;
        s[0] = n ? root_word(n == 2 ? a[1] : 0, a[0], r1, r0) : 0;
        if (r) r[0] = r0, r[1] = r1;
    } else if (n <= sqrt_word_max) {
        root_two(s, r, a, n);
        w = 2;
    } else if (n <= sqrt_small_max) {
        run_small(s, r, a, n, want, tu);
        w = (n + 1) / 2;
    } else {
        sqrt_plan p;
        const uint64_t room = e.stack.room(1);
        const status st = sqrt_query(n, want, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
        if (!st.ok()) return st;
        sqrt_execute(p, e, s, r, a, tu);
        w = (n + 1) / 2;
    }
    if (w < m) std::memset(s + w, 0, (m - w) * sizeof(limb));
    if (r && w < m) std::memset(r + w + 1, 0, (m - w) * sizeof(limb));
    return ok_status();
}

sqrt_info sqrt_describe(const sqrt_plan &p) noexcept {
    return {sqrt_method(p.method), residue_kind(p.res.kind), p.res.ring};
}

const char *sqrt_method_name(sqrt_method m) noexcept {
    switch (m) {
    case sqrt_method::word: return "word";
    case sqrt_method::single: return "single";
    }
    return "?";
}

}  // namespace sbn4::plan
