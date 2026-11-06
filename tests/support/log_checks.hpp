// SPDX-License-Identifier: LGPL-3.0-or-later
// The log checks for the gates (tests/gate/fp_log_gate.cpp, fp_log_large_gate.cpp; docs/proofs/fp-log.md): against
// exp_ref.hpp's exp (the gates' own: no tables, no log 2), |z - f(x)| < 2^leps decided on integers with the reference's
// error counted: delta = Y e^-z - 1 (Y = x, resp. 1 + x, exactly), |log(1 + delta)| <= |delta| (1 + 2^-7) for |delta|
// <= 2^-8; above (leps near or above zero) the interval e^(z - a) < Y < e^(z + a), a = 2^min(leps, 64 L2 + 2) (the
// kernels' 4 units: stronger than the contract). The planned calls (plan/flog.hpp) as exp_checks.hpp's: each plan in a
// frame of exactly its quote ending at a PROT_NONE page, the same plan at that limit, one byte below insufficient
// needing exactly the quote; the one-call API (nothing allocated; half the quote insufficient, z untouched).
#pragma once
#include "plan/flog.hpp"
#include "support/exp_checks.hpp"

namespace logchk {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using big = std::vector<limb>;
using namespace expref;
inline uint64_t wide_cases;
inline double worst[2];

// Y = x (log) or 1 + x (log1p) as Yb 2^sy exactly (Y > 0)
inline void y_of(bool p1, const fx &x, big &Yb, int64_t &sy) {
    const int64_t n = sbn4::fp::len(x.ns);
    big X(x.d, x.d + n);
    trim(X);
    const int64_t sx = 64 * (x.e - n);
    if (!p1) {
        Yb = X, sy = sx;
        return;
    }
    sy = sx < 0 ? sx : 0;
    const big Xs = shl(X, sx - sy), one = pow2(-sy);
    Yb = (x.ns & sbn4::fp::sign_bit) ? subb(one, Xs) : addb(Xs, one);
}

// fx of a signed integer V 2^(64 g) (V's limbs in buf)
inline fx fx_of(big &buf, int64_t g, bool neg) {
    trim(buf);
    if (buf.empty()) return fx{nullptr, 0, 0};
    return fx{buf.data(), g + int64_t(buf.size()), uint64_t(buf.size()) | (neg ? sbn4::fp::sign_bit : 0)};
}

// sign(A 2^sa - B 2^sb) for naturals
inline int cmp_scaled(const big &A, int64_t sa, const big &B, int64_t sb) {
    const int64_t s = std::min(sa, sb);
    return cmpb(shl(A, sa - s), shl(B, sb - s));
}

// e^v 2^F within err as refv; v = 0: exactly 1
inline refv exp_of(const fx &v, int64_t nb) {
    if (!sbn4::fp::len(v.ns)) {
        refv r;
        r.F = nb + 96;
        r.E = pow2(r.F);
        r.err = {};
        return r;
    }
    return ref_exp(v, nb, std::max<int64_t>(10, int64_t(std::sqrt(double(nb)))));
}

// log 2 2^F within N units: sum_(j >= 1) floor(2^F / (j 2^j))
inline big log2_ref(int64_t F, int64_t &units) {
    big S, t = pow2(F);
    int64_t j = 1;
    for (;; ++j) {
        t = shr(t, 1);   // 2^(F - j)
        if (t.empty()) break;
        S = addb(S, divsmall(t, limb(j)));
    }
    units = j + 1;
    return S;
}

// |z - f(x)| < 2^leps and f's sign (z: len(r.ns) limbs on grid L2 = (leps - 2) >> 6; need: f's need at leps)
inline void value(bool p1, const limb *z, const fxr &r, const fx &x, int64_t leps, int64_t need, const char *what) {
    const char *nm = p1 ? "log1p" : "log";
    const int64_t nz = sbn4::fp::len(r.ns), L2 = (leps - 2) >> 6;
    big Yb;
    int64_t sy;
    y_of(p1, x, Yb, sy);
    // the sign: f(x) > 0 iff Y > 1
    if (nz) {
        const bool yneg = cmp_scaled(Yb, sy, big{1}, 0) < 0;
        CHECK_MSG(bool(r.ns & sbn4::fp::sign_bit) == yneg, "%s %s: sign", nm, what);
    }
    // delta = Y e^-z - 1: M = Yb E (scale 2^(sy - F)) against T = 1
    big zb(z, z + nz);
    const fx mz = fx_of(zb, L2, !(r.ns & sbn4::fp::sign_bit) && nz);   // -z
    const int64_t nb = -leps + 24 + (leps < 0 ? 0 : 24);
    const refv ref = exp_of(mz, nb);
    const big M = mulb(Yb, ref.E), eM = addb(mulb(Yb, ref.err), big{1});
    // compare at scale 2^(sy - F): T = 2^(F - sy) (sy - F < 0 always: F > -sy for the scales here)
    const int64_t sc = sy - ref.F;
    const big Ms = sc >= 0 ? shl(M, sc) : M, eMs = sc >= 0 ? shl(eM, sc) : eM;
    const int64_t ts = sc >= 0 ? 0 : -sc;   // T = 2^ts in Ms's units
    const big T = pow2(ts);
    const big dif = cmpb(Ms, T) >= 0 ? subb(Ms, T) : subb(T, Ms);
    const big dtot = addb(dif, eMs);
    if (cmpb(shl(dtot, 8), T) < 0) {   // |delta| < 2^-8: |log(1 + delta)| <= |delta| (1 + 2^-7) < 2^leps
        const big lhs = addb(shl(dtot, 7), dtot);   // dtot (2^7 + 1)
        const int64_t rs = ts + leps + 7;            // 2^leps T 2^7
        const bool ok = rs >= 0 && cmpb(lhs, pow2(rs)) < 0;
        CHECK_MSG(ok, "%s %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, neg %d)", nm, what, (long long)leps,
                  (long long)need, (long long)sbn4::fp::len(x.ns), (long long)x.e, int(bool(x.ns & sbn4::fp::sign_bit)));
        if (!dif.empty()) worst[p1] = std::max(worst[p1], std::exp2(double(bitlen(dif) - (ts + leps))));
        return;
    }
    // the interval: e^(z - a) < Y < e^(z + a), a = 2^min(leps, 64 L2 + 2) (the kernel's 4 units: stronger than the
    // contract; z - a, z + a exact on grid g)
    ++wide_cases;
    const int64_t la = std::min<int64_t>(leps, 64 * L2 + 2);
    const int64_t g = std::min<int64_t>(L2, la >= 0 ? la / 64 : -((-la + 63) / 64));
    const big a = pow2(la - 64 * g);
    big Zg = shl(big(z, z + nz), 64 * (L2 - g));
    trim(Zg);
    const bool zneg = r.ns & sbn4::fp::sign_bit;
    for (int side = 0; side < 2; ++side) {   // side 0: z - a, 1: z + a
        // V = z + (side ? a : -a), signed
        big V;
        bool vneg;
        const bool add = (side == 1) != zneg;   // |z| + a, else ||z| - a|
        if (add) V = addb(Zg, a), vneg = zneg;
        else if (cmpb(Zg, a) >= 0) V = subb(Zg, a), vneg = zneg;
        else V = subb(a, Zg), vneg = !zneg;
        const fx v = fx_of(V, g, vneg && !V.empty());
        const refv e = exp_of(v, nb);
        // Y 2^F against E -+ err
        const int64_t s2 = std::min<int64_t>(sy + e.F, 0);
        const big Ys = shl(Yb, sy + e.F - s2), Eh = shl(addb(e.E, e.err), -s2);
        const big El = shl(cmpb(e.E, e.err) >= 0 ? subb(e.E, e.err) : big{}, -s2);
        const bool ok = side == 0 ? cmpb(Ys, Eh) > 0 : cmpb(Ys, El) < 0;
        CHECK_MSG(ok, "%s %s: |error| >= 2^%lld on the %s side (k %lld, e %lld)", nm, what, (long long)leps,
                  side ? "upper" : "lower", (long long)need, (long long)x.e);
    }
}

// z normalized on grid L2 within need limbs, then value()
inline void check(bool p1, const limb *z, const fxr &r, const fx &x, int64_t leps, const char *what) {
    const int64_t need = p1 ? sbn4::fp::log1p_need(x, leps) : sbn4::fp::log_need(x, leps), L2 = (leps - 2) >> 6;
    const int64_t nz = sbn4::fp::len(r.ns);
    const char *nm = p1 ? "log1p" : "log";
    CHECK_MSG(nz >= 0 && nz <= need, "%s %s: n %lld need %lld", nm, what, (long long)nz, (long long)need);
    if (nz < 0 || nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2, "%s %s: not normalized on grid L2 (n %lld, "
              "e %lld, L2 %lld)", nm, what, (long long)nz, (long long)r.e, (long long)L2);
    value(p1, z, r, x, leps, need, what);
}

// The plan at need k: its exact quote, executed there; the same plan at that limit; one byte below insufficient
inline void planned(bool p1, const fx &x, int64_t leps, const char *what, const sbn4::plan::fp_exp_basis *b = nullptr) {
    const int64_t k = p1 ? sbn4::fp::log1p_need(x, leps) : sbn4::fp::log_need(x, leps);
    if (k <= sbn4::core::fp::log_max_limbs) return;
    sbn4::plan::fp_log_plan p;
    const auto &tu = sbn4::plan::default_tuning();
    const sbn4::status s = sbn4::plan::fp_log_query(k, p1, {0, 1}, p, tu, b);
    if (!s.ok()) {
        CHECK_MSG(s.c == sbn4::code::unsupported, "%s %s: query code %d", p1 ? "log1p" : "log", what, int(s.c));
        return;
    }
    CHECK(p.frame_bytes <= expchk::guard_room);
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    sbn4::frame f(expchk::guard + expchk::guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = sbn4::plan::fp_log_execute(p, sbn4::exec{f}, z.data(), x, tu, b);
    CHECK(f.used() == 0);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    check(p1, z.data(), r, x, leps, what);
    sbn4::plan::fp_log_plan q;
    CHECK(sbn4::plan::fp_log_query(k, p1, {p.frame_bytes, 1}, q, tu, b).ok() && q.frame_bytes == p.frame_bytes);
    const sbn4::status s3 = sbn4::plan::fp_log_query(k, p1, {p.frame_bytes - 1, 1}, q, tu, b);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s: one byte below the quote: code %d",
              what, int(s3.c));
}

// The one-call API: ok in a region's exec, nothing allocated, the plan's bits; half the quote: insufficient, z untouched
inline void fresh(bool p1, const fx &x, int64_t leps, const char *what, const sbn4::plan::fp_exp_basis *b = nullptr) {
    const int64_t k = p1 ? sbn4::fp::log1p_need(x, leps) : sbn4::fp::log_need(x, leps);
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 4);
    fxr r{};
    allocation_watch_start();
    const sbn4::status s = b ? (p1 ? sbn4::fp::log1p(expchk::reg.exec(), r, z.data(), x, leps, *b)
                                   : sbn4::fp::log(expchk::reg.exec(), r, z.data(), x, leps, *b))
                             : (p1 ? sbn4::fp::log1p(expchk::reg.exec(), r, z.data(), x, leps)
                                   : sbn4::fp::log(expchk::reg.exec(), r, z.data(), x, leps));
    CHECK(allocation_watch_stop() == 0);
    CHECK(s.ok());
    if (s.ok()) check(p1, z.data(), r, x, leps, what);
    sbn4::plan::fp_log_plan p;
    const auto &tu = sbn4::plan::default_tuning();
    if (k <= sbn4::core::fp::log_max_limbs || !sbn4::plan::fp_log_query(k, p1, {0, 1}, p, tu, b).ok() || !p.frame_bytes)
        return;
    const uint64_t room = p.frame_bytes / 2;
    std::vector<limb> z2(z.size(), 0x77);
    fxr r2{1234, 5678};
    sbn4::frame f(expchk::guard + expchk::guard_room - room, room);
    const sbn4::status s2 = sbn4::plan::fp_log_fresh(sbn4::exec{f}, r2, z2.data(), x, leps, p1, tu, b);
    CHECK_MSG(s2.c == sbn4::code::insufficient && s2.needed > room && s2.needed <= p.frame_bytes && f.used() == 0,
              "%s at half the quote: code %d needed %llu (quote %llu)", what, int(s2.c), (unsigned long long)s2.needed,
              (unsigned long long)p.frame_bytes);
    CHECK(r2.e == 1234 && r2.ns == 5678 && std::all_of(z2.begin(), z2.end(), [](limb v) { return v == 0x77; }));
    // the quote of a short frame runs it (contract 02, 2026-11-06: the products' needs were left out): from half the
    // quote and from none, a frame of exactly the needed bytes
    for (const uint64_t short_room : {room, uint64_t(0)}) {
        sbn4::frame f0(expchk::guard + expchk::guard_room - short_room, short_room);
        const sbn4::status s0 = sbn4::plan::fp_log_fresh(sbn4::exec{f0}, r2, z2.data(), x, leps, p1, tu, b);
        CHECK(s0.c == sbn4::code::insufficient && s0.needed <= expchk::guard_room);
        if (s0.c != sbn4::code::insufficient || s0.needed > expchk::guard_room) continue;
        sbn4::frame f1(expchk::guard + expchk::guard_room - s0.needed, s0.needed);
        const sbn4::status s1 = sbn4::plan::fp_log_fresh(sbn4::exec{f1}, r2, z2.data(), x, leps, p1, tu, b);
        CHECK_MSG(s1.ok(), "%s at the quote %llu of %llu bytes: code %d needed %llu", what,
                  (unsigned long long)s0.needed, (unsigned long long)short_room, int(s1.c), (unsigned long long)s1.needed);
        if (s1.ok() && !(r2.e == r.e && r2.ns == r.ns && std::equal(z.begin(), z.begin() + int64_t(sbn4::fp::len(r.ns)), z2.begin())))
            check(p1, z2.data(), r2, x, leps, what);
    }
}

}  // namespace logchk
