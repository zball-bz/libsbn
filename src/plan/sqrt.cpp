// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer square root by fsqrt_residue (plan/sqrt.hpp, docs/design/sqrt.md).
#include "plan/sqrt.hpp"
#include "api/fp.hpp"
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

// The root and remainder from the verdict and X = (a - sc^2) mod M (sc of sn = m + 1 limbs, its top limb the nearest
// integer's carry): certain, or X <= M / 2 (the top bit clear), r = X; else the nearest integer was one too large: sc - 1
// and r = X + 2 sc - 1 - M, that is (X + 2 sc - 1) mod B^sn (low, M = B^L) or (X + 2 sc) mod B^sn (a ring, M = B^L - 1):
// r <= 2 s < B^sn, and B^sn divides B^L. r of sn limbs, or null (the root only).
void settle_root(limb *sc, size_t sn, limb *r, const limb *X, size_t L, bool certain, residue_kind kind) noexcept {
    if (certain || !(X[L - 1] >> 63)) {
        if (r) std::memcpy(r, X, sn * sizeof(limb));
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
    if (residue_ring(p.res, sn, sn, tu)) return;
    if (sn < sqrt_ntt48_ring_min) return;
    (void)residue_ntt48_ring(p.res, sn, sn);
}

// single: Z (m + 1), Qe (m + 2), then the fp root (its route's frame above the S kernel's inline range) or, after it, X
// (L), the ring's hold and the larger of its forward and the residue step; exact takes no residue.
status single_quote(sqrt_plan &p, const tuning &tu, int force) noexcept {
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
        const mul_rule rule{&tu, p.threads, false};
        res = limbs_bytes(p.res.ring) + residue_hold_bytes(p.res) +
              std::max<uint64_t>(residue_prepare_bytes(p.res), residue_step_bytes(p.res, sn, sn, rule, true));
    }
    p.frame_bytes = limbs_bytes(sn) + limbs_bytes(m + 2) + std::max(fpb, res);
    return ok_status();
}

void run_word(const sqrt_plan &p, limb *s, limb *r, const limb *a) noexcept {
    limb r1, r0;
    s[0] = root_word(p.na == 2 ? a[1] : 0, a[0], r1, r0);
    if (r) r[0] = r0, r[1] = r1;
}

void run_single(const sqrt_plan &p, const exec &e, limb *s, limb *r, const limb *a, const tuning &tu) noexcept {
    const size_t na = size_t(p.na), m = (na + 1) / 2, sn = m + 1;
    const root_want want = root_want(p.want);
    frame_scope scope(e.stack);
    limb *Z = e.stack.take<limb>(sn), *Qe = e.stack.take<limb>(m + 2);
    fxr o{};
    const status st = fp::sqrt(e, o, Z, fx{a, int64_t(na), uint64_t(na)}, guard_leps, tu);
    SBN4_INVARIANT(st.ok(), "sqrt single: the fp root within the plan's quote");
    (void)st;
    grid_limbs(Qe, m + 2, Z, o, -1);
    const bool certain = guard_settle(Qe, m);
    limb *sc = Qe + 1;   // sn limbs: the nearest integer is B^m for sqrt(a) within guard_margin / B below it
    if (want == root_want::exact || (want == root_want::root && certain)) {
        std::memcpy(s, sc, m * sizeof(limb));
        return;
    }
    limb *X = e.stack.take<limb>(size_t(p.res.ring));
    const residue_engine eng = residue_prepare(p.res, e, sc, sn);
    residue_of(eng, e, X, a, na, sc, sn, sc, sn, mul_rule{&tu, p.threads, false}, tu);
    settle_root(sc, sn, r, X, eng.L, certain, eng.kind);
    std::memcpy(s, sc, m * sizeof(limb));
}

}  // namespace

sqrt_method sqrt_method_for(size_t na) noexcept { return na <= 2 ? sqrt_method::word : sqrt_method::single; }

status sqrt_query_method(size_t na, root_want want, sqrt_method m, const mul_limits &lim, sqrt_plan &out,
                         const tuning &tu, int residue) noexcept {
    SBN4_REQUIRE(na >= 1, "sqrt query: na >= 1");
    sqrt_plan p{};
    p.na = na;
    p.threads = lim.threads ? lim.threads : 1;
    p.method = uint8_t(m);
    p.want = uint8_t(want);
    status st = ok_status();
    switch (m) {
    case sqrt_method::word:
        if (na > 2) return unsupported();
        break;
    case sqrt_method::single:
        st = single_quote(p, tu, residue);
        break;
    }
    if (!st.ok()) return st;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status sqrt_query(size_t na, root_want want, const mul_limits &lim, sqrt_plan &p, const tuning &tu) noexcept {
    return sqrt_query_method(na, want, sqrt_method_for(na), lim, p, tu);
}

void sqrt_execute(const sqrt_plan &p, const exec &e, limb *s, limb *r, const limb *a, const tuning &tu) noexcept {
    SBN4_REQUIRE(a[p.na - 1] != 0, "sqrt execute: a's top limb nonzero");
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
    const size_t m = (na + 1) / 2;
    size_t n = na;
    while (n && !a[n - 1]) --n;
    size_t w = 1;   // the root's limbs written
    if (n <= 2) {
        limb r1 = 0, r0 = 0;
        s[0] = n ? root_word(n == 2 ? a[1] : 0, a[0], r1, r0) : 0;
        if (r) r[0] = r0, r[1] = r1;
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
