// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sin, cos, tan, atan above the S tier (plan/ftrig.hpp, docs/proofs/fp-trig.md sections 10-16) through the exec
// entries (api/fp.hpp): |z - f(x)| < 2^leps decided by tests/support/trig_checks.hpp (the gate's own pi, sin and cos);
// z normalized within its need on grid L2, no write below z, the input unchanged, the same bits twice. k from 505 to
// 1600: x in [1/2, 1) (no pi), [1, 1000) (pi / 2 from the table), exponents to 30 and 400 .. 512 limbs (pi / 2 as
// 2 atan(1) beyond the table), small, moderately small and tiny x (the plan's tiny path), tan near multiples of pi / 2
// (or size_limit where the pole's distance is beyond the plan's), atan's +-1 and |x| >= 1 (pi / 2 from the table or
// computed), tiny x at and far past the tiny path's threshold; at 2100 and 4096 limbs (chunks of more than 8 limbs) the
// identities sin^2 + cos^2 = 1 and tan(atan x) = x. The plan's query: s_kernel to trig_s_every, the quote's frame enough.
// `extended [cap]` (config/extended.json): k 505 and the 1/16-octave grid from 512 to the cap (8192) for all seven
// functions through the exec entries against the T reference: [1/2, 1), [1, 1000), B^-3 .. B^-(k/4 + 3) (the working
// limbs to 5k / 4 + 3), atan of 1 .. 3-limb exponents, asin and acos of [1/2, 1) and 1 - B^-(k/2), atan2 in a quadrant
// and at a small angle.
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/trig_checks.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace trigref;
using trigchk::fn;
using trigchk::at_bits;
using trigchk::below_pow2;
gate::rng R(0x51e7a9);
sbn4::region reg;

constexpr size_t out_cap = 8192;
gate::guarded<limb> out1(out_cap), out2(out_cap);
constexpr limb canary = 0x5ca1ab1e0ddba11ull;
limb *place(gate::guarded<limb> &g, int64_t need) {
    limb *z = g.data() + out_cap - size_t(need);
    for (int i = 1; i <= 4; ++i) z[-i] = canary;
    return z;
}
bool below_intact(const limb *z) { return z[-1] == canary && z[-2] == canary && z[-3] == canary && z[-4] == canary; }
const char *names[] = {"sin", "cos", "tan", "atan"};
uint64_t cases[4], limits = 0;

int64_t top_of(fn f, const fx &x) {
    switch (f) {
    case trigchk::SIN: return sbn4::fp::sin_top(x);
    case trigchk::COS: return 0;
    case trigchk::TAN: return sbn4_fp_tan_top(&x, nullptr);
    default: return sbn4::fp::atan_top(x);
    }
}
sbn4::status call(fn f, fxr &r, limb *z, const fx &x, int64_t leps) {
    switch (f) {
    case trigchk::SIN: return sbn4::fp::sin(reg.exec(), r, z, x, leps);
    case trigchk::COS: return sbn4::fp::cos(reg.exec(), r, z, x, leps);
    case trigchk::TAN: return sbn4::fp::tan(reg.exec(), r, z, x, leps);
    default: return sbn4::fp::atan(reg.exec(), r, z, x, leps);
    }
}

void one(fn f, const fx &x, int64_t leps, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, need = top_of(f, x) - L2;
    if (need <= 0 || need > int64_t(out_cap) - 8) return;
    limb *z = place(out1, need), *z2 = place(out2, need);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{7, 7}, r2{7, 7};
    const sbn4::status st = call(f, r, z, x, leps), st2 = call(f, r2, z2, x, leps);
    const char *nm = names[f];
    if (f == trigchk::TAN && st.c == sbn4::code::unsupported) {   // the pole's distance beyond the plan's (or unknown)
        int64_t lz = 0;
        (void)sbn4::core::fp::tan_need(x, leps, &lz);
        CHECK_MSG(st.about == sbn4::subject::size_limit && lz > need && r.e == 7, "tan %s: unsupported at lz %lld, k %lld",
                  what, (long long)lz, (long long)need);
        ++limits;
        return;
    }
    CHECK_MSG(st.ok() && st2.ok(), "%s %s: status %d (k %lld)", nm, what, int(st.c), (long long)need);
    if (!st.ok()) return;
    ++cases[f];
    const int64_t nz = sbn4::fp::len(r.ns);
    CHECK_MSG(nz >= 0 && nz <= need && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", nm, what, (long long)nz,
              (long long)need);
    if (nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2, "%s %s: not normalized on grid L2", nm, what);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(nz) * 8) == 0, "%s %s: not deterministic", nm, what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    const bool ok = trigchk::value_ok(f, x, x, fx{z, r.e, r.ns}, leps);
    CHECK_MSG(ok, "%s %s: |error| >= 2^%lld (k %lld, x.e %lld, n %lld, neg %d)", nm, what, (long long)leps, (long long)need,
              (long long)x.e, (long long)sbn4::fp::len(x.ns), int(bool(x.ns & sbn4::fp::sign_bit)));
}

struct operand {
    big d;
    fx v;
};
operand make(size_t n, int64_t e, limb top, bool neg) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}
int64_t leps_for(fn f, const fx &x, int64_t k) { return 64 * (top_of(f, x) - k) + 2 + int64_t(R.below(64)); }

void cases_k(int64_t k, bool wide) {
    const size_t uk = size_t(k);
    static const limb one_l = 1;
    const bool ng = R.below(2);
    for (fn f : {trigchk::SIN, trigchk::COS, trigchk::TAN}) {
        operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
        one(f, a.v, leps_for(f, a.v, k), "[1/2, 1)");
        operand b = make(uk + 2, 1, 1 + R.below(1000), ng);
        one(f, b.v, leps_for(f, b.v, k), "[1, 1000)");
        if (wide) {
            operand c = make(uk / 2 + 1, 1 + int64_t(R.below(30)), R(), ng);
            one(f, c.v, leps_for(f, c.v, k), "to B^30");
            operand d = make(uk + 1, -int64_t(R.below(3)), R(), ng);
            one(f, d.v, leps_for(f, d.v, k), "small");
            operand m = make(uk + 1, -3 - int64_t(R.below(uk / 4 + 1)), R(), ng);   // the working limbs to 5k / 4 + 3
            one(f, m.v, leps_for(f, m.v, k), "B^-3 .. B^-(k/4 + 3)");
            operand l = make(2 * uk + 3, int64_t(R.below(2)), R() | 1, ng);
            one(f, l.v, leps_for(f, l.v, k), "2k + 3 limbs");
            operand t = make(2, -int64_t(uk) / 2 - 2, R(), ng);
            one(f, t.v, leps_for(f, t.v, k), "tiny");
            if (f != trigchk::COS) {   // tiny just past the threshold (x^3 well above the result's last limb)
                operand t2 = make(uk + 1, -int64_t(uk) / 4 - 2, R(), ng);
                one(f, t2.v, leps_for(f, t2.v, k), "tiny at the threshold");
            }
        }
    }
    if (wide) {   // x.e 400 .. 512: pi / 2 at WR = Wd + x.e + 2 beyond the table from k 530 on (2 atan(1))
        operand h = make(4, 400 + int64_t(R.below(113)), R(), ng);
        one(trigchk::SIN, h.v, leps_for(trigchk::SIN, h.v, k), "x.e to 512");
        // tan near q pi / 2: x = floor(q pi / 2 B^n) B^-n + small (n = k + 3), the pole's zero limbs about n
        const int64_t n = k + 3, q = 1 + int64_t(R.below(7));
        int64_t pe;
        big P = shr(mulb(pi_ref(64 * n + 64, pe), big{limb(q)}), 65);
        P = addb(P, big{limb(R.below(3))});
        const fx x{P.data(), int64_t(P.size()) - n, uint64_t(P.size()) | (ng ? sbn4::fp::sign_bit : 0)};
        one(trigchk::TAN, x, leps_for(trigchk::TAN, x, k), "near q pi / 2");
        // tan a little off a pole: lz about k / 4
        big P2 = shr(mulb(pi_ref(64 * n + 64, pe), big{limb(q)}), 65);
        big off(size_t(n - k / 4), 0);
        off.back() = R() | 1;
        P2 = addb(P2, off);
        const fx x2{P2.data(), int64_t(P2.size()) - n, uint64_t(P2.size())};
        one(trigchk::TAN, x2, leps_for(trigchk::TAN, x2, k), "B^-k/4 off a pole");
    }
    {
        operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
        one(trigchk::ATAN, a.v, leps_for(trigchk::ATAN, a.v, k), "[1/2, 1)");
        operand b = make(uk + 2, 1 + int64_t(R.below(3)), R(), ng);
        one(trigchk::ATAN, b.v, leps_for(trigchk::ATAN, b.v, k), "large");
        if (wide) {
            operand d = make(uk + 1, -int64_t(R.below(3)), R(), ng);
            one(trigchk::ATAN, d.v, leps_for(trigchk::ATAN, d.v, k), "small");
            operand m = make(uk + 1, -3 - int64_t(R.below(uk / 4 + 1)), R(), ng);
            one(trigchk::ATAN, m.v, leps_for(trigchk::ATAN, m.v, k), "B^-3 .. B^-(k/4 + 3)");
            operand e = make(uk + 1, -int64_t(uk) / 4 + 1, R(), ng);
            one(trigchk::ATAN, e.v, leps_for(trigchk::ATAN, e.v, k), "moderately small");
            operand t = make(2, -int64_t(uk) / 2 - 2, R(), ng);
            one(trigchk::ATAN, t.v, leps_for(trigchk::ATAN, t.v, k), "tiny");
            operand t2 = make(uk + 1, -int64_t(uk) / 4 - 2, R(), ng);
            one(trigchk::ATAN, t2.v, leps_for(trigchk::ATAN, t2.v, k), "tiny at the threshold");
            const fx o{&one_l, 1, 1 | (ng ? sbn4::fp::sign_bit : 0)};
            one(trigchk::ATAN, o, leps_for(trigchk::ATAN, o, k), "+-1");
        }
    }
}

// the larger sizes by identities on integers (the references' cost past the gate's 5 s): sin^2 + cos^2 - 1 within
// 2^(leps + 2) (each within 2^leps: |s^2 + c^2 - 1| <= 2 (|s| + |c|) 2^leps + 2^(2 leps)), and tan(atan x) - x within
// 2^(leps + 3) (tan' = 1 + x^2 <= 2 on |z| <= pi / 4, plus tan's own 2^leps): the planned primal (exp(i t)) and dual
// (atan) against each other, with chunks of more than 8 limbs (the complex splitting's nodes of 1 and 2 terms)
void identities(int64_t k) {
    operand a = make(size_t(k) + 1, 0, R() | limb(1) << 63, false);
    const int64_t leps = -64 * k + 2;
    std::vector<limb> s(size_t(k) + 8), c(size_t(k) + 8), at(size_t(k) + 8), tz(size_t(k) + 8);
    fxr rs{}, rc{}, ra{}, rt{};
    CHECK(sbn4::fp::sin(reg.exec(), rs, s.data(), a.v, leps).ok() && sbn4::fp::cos(reg.exec(), rc, c.data(), a.v, leps).ok());
    const int64_t F = 64 * k;   // both on grid -k (their grid L2 = -k)
    const sv S = at_bits(fx{s.data(), rs.e, rs.ns}, F), C = at_bits(fx{c.data(), rc.e, rc.ns}, F);
    const sv one2{pow2(2 * F), false};
    const sv d = ssub(sadd(smul(S, S), smul(C, C)), one2);   // scale 2F
    CHECK_MSG(below_pow2(d.m, 2 * F + leps + 2), "sin^2 + cos^2 at k %lld: off by 2^%lld", (long long)k,
              (long long)(bitlen(d.m) - 2 * F));
    ++cases[0], ++cases[1];
    // z = atan(x), then tan(z) - x
    CHECK(sbn4::fp::atan(reg.exec(), ra, at.data(), a.v, leps).ok());
    const fx zf{at.data(), ra.e, ra.ns};
    const int64_t lt = 64 * (sbn4_fp_tan_top(&zf, nullptr) - k) + 2;
    CHECK(sbn4::fp::tan(reg.exec(), rt, tz.data(), zf, lt).ok());
    const sv d2 = ssub(at_bits(fx{tz.data(), rt.e, rt.ns}, F), at_bits(a.v, F));
    CHECK_MSG(below_pow2(d2.m, F + leps + 3) || below_pow2(d2.m, F + lt + 3), "tan(atan x) - x at k %lld: 2^%lld", (long long)k,
              (long long)(bitlen(d2.m) - F));
    ++cases[2], ++cases[3];
}

// ---- extended (config/extended.json): the 1/16-octave grid from 505 to the cap, every function through the exec entries
// against the T reference (sin, cos, tan of one x per kind: one reference evaluation) ----
uint64_t ext_cases[7], ext_limits = 0;
int64_t top7(fn f, const fx &x, const fx &y) {
    switch (f) {
    case trigchk::ASIN: return sbn4::fp::asin_top(x);
    case trigchk::ACOS: return sbn4::fp::acos_top(x);
    case trigchk::ATAN2: return sbn4::fp::atan2_top(y, x);
    default: return top_of(f, x);
    }
}
void ext_one(fn f, const fx &x, const fx &y, int64_t k, const char *what) {
    const int64_t leps = 64 * (top7(f, x, y) - k) + 2 + int64_t(R.below(64)), need = k + 2;
    std::vector<limb> z(size_t(need) + 8, 0x5ca1ab1e0ddba11ull);
    fxr r{7, 7};
    const sbn4::status st = f == trigchk::ASIN    ? sbn4::fp::asin(reg.exec(), r, z.data(), x, leps)
                            : f == trigchk::ACOS  ? sbn4::fp::acos(reg.exec(), r, z.data(), x, leps)
                            : f == trigchk::ATAN2 ? sbn4::fp::atan2(reg.exec(), r, z.data(), y, x, leps)
                                                  : call(f, r, z.data(), x, leps);
    static const char *nm7[] = {"sin", "cos", "tan", "atan", "asin", "acos", "atan2"};
    if (f == trigchk::TAN && st.c == sbn4::code::unsupported) {
        CHECK(st.about == sbn4::subject::size_limit && st.value == sbn4::spec::limit_fp_tan_pole.id && r.e == 7);
        ++ext_limits;
        return;
    }
    CHECK_MSG(st.ok(), "%s %s at k %lld: code %d", nm7[f], what, (long long)k, int(st.c));
    if (!st.ok()) return;
    const int64_t nz = sbn4::fp::len(r.ns), L2 = (leps - 2) >> 6;
    CHECK_MSG(nz <= k && (nz == 0 ? r.e == 0 && r.ns == 0 : z[size_t(nz - 1)] != 0 && r.e - nz == L2), "%s %s at k %lld: not normalized",
              nm7[f], what, (long long)k);
    CHECK_MSG(trigchk::value_ok(f, x, y, fx{z.data(), r.e, r.ns}, leps), "%s %s at k %lld: |error| >= 2^%lld (x.e %lld, n %lld)", nm7[f],
              what, (long long)k, (long long)leps, (long long)x.e, (long long)sbn4::fp::len(x.ns));
    ++ext_cases[f];
}
void ext_point(int64_t k) {
    const size_t uk = size_t(k);
    const bool ng = R.below(2);
    using trigchk::SIN, trigchk::COS, trigchk::TAN, trigchk::ATAN, trigchk::ASIN, trigchk::ACOS, trigchk::ATAN2;
    operand a = make(uk + 1, 0, R() | limb(1) << 63, ng), b = make(uk + 2, 1, 1 + R.below(1000), ng),
            m = make(uk + 1, -3 - int64_t(R.below(uk / 4 + 1)), R(), ng);
    for (fn f : {SIN, COS, TAN}) {
        ext_one(f, a.v, a.v, k, "[1/2, 1)");
        ext_one(f, b.v, b.v, k, "[1, 1000)");
        ext_one(f, m.v, m.v, k, "B^-3 .. B^-(k/4 + 3)");
    }
    operand g = make(uk + 2, 1 + int64_t(R.below(3)), R(), ng);
    ext_one(ATAN, a.v, a.v, k, "[1/2, 1)");
    ext_one(ATAN, g.v, g.v, k, "large");
    ext_one(ATAN, m.v, m.v, k, "B^-3 .. B^-(k/4 + 3)");
    for (fn f : {ASIN, ACOS}) ext_one(f, a.v, a.v, k, "[1/2, 1)");
    {   // 1 - delta, delta about B^-(k / 2)
        const int64_t d = k / 2, n = d + 4;
        big D(size_t(n - d), 0);
        for (auto &w : D) w = R();
        D.back() = R() | 1;
        big X = subb(shl(big{1}, 64 * n), D);
        trim(X);
        const fx x{X.data(), int64_t(X.size()) - n, uint64_t(X.size()) | (ng ? sbn4::fp::sign_bit : 0)};
        for (fn f : {ASIN, ACOS}) ext_one(f, x, x, k, "1 - B^-(k/2)");
    }
    operand y = make(uk + 1, 0, R() | limb(1) << 63, R.below(2)), x = make(uk + 2, 0, R() | limb(1) << 63, R.below(2));
    ext_one(ATAN2, x.v, y.v, k, "a quadrant");
    operand ys = make(uk + 1, -3 - int64_t(R.below(uk / 4 + 1)), R(), R.below(2)), xs = make(uk + 1, 0, R() | limb(1) << 63, false);
    ext_one(ATAN2, xs.v, ys.v, k, "a small angle");
}

// the query: the S kernel within its tier (sin, cos, atan), the plan above it and for tan; the quote runs it
void queries() {
    for (auto fn_ : {sbn4::plan::fp_trig_fn::sin, sbn4::plan::fp_trig_fn::tan, sbn4::plan::fp_trig_fn::atan})
        for (int64_t k : {int64_t(504), int64_t(505), int64_t(4096)}) {
            sbn4::plan::fp_trig_plan p{};
            CHECK(sbn4::plan::fp_trig_query(k, fn_, sbn4::plan::mul_limits{0, 1}, p).ok() && p.k == k);
            // (the S kernel for every argument to trig_s_every; to 504 the plan's path quoted, the S kernel by argument)
            CHECK(bool(p.s_kernel) == (fn_ != sbn4::plan::fp_trig_fn::tan && sbn4::core::fp::trig_s_every(k)));
            CHECK(p.s_kernel || p.frame_bytes > 0);
            sbn4::plan::fp_trig_plan q{};
            if (!p.s_kernel) {   // one byte short of the quote: insufficient, the quote as needed
                const sbn4::status st = sbn4::plan::fp_trig_query(k, fn_, sbn4::plan::mul_limits{p.frame_bytes - 1, 1}, q);
                CHECK(st.c == sbn4::code::insufficient && st.needed == p.frame_bytes);
            }
        }
    sbn4::plan::fp_trig_plan p{};
    CHECK(sbn4::plan::fp_trig_query(sbn4::plan::fp_trig_kmax() + 1, sbn4::plan::fp_trig_fn::cos, sbn4::plan::mul_limits{0, 1}, p)
              .about == sbn4::subject::size_limit);
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    if (argc > 1 && !std::strcmp(argv[1], "extended")) {
        const int64_t cap = argc > 2 ? std::atoll(argv[2]) : 8192;
        unsigned points = 1;
        ext_point(505);           // (the S tier's edge)
        for (int i = 0;; ++i) {   // round(16 2^(i/16)) from 505 to the cap
            const int64_t k = std::llround(16 * std::exp2(i / 16.0));
            if (k > cap) break;
            if (k < 505) continue;
            const double tk = gate::seconds();
            ext_point(k);
            ++points;
            if (std::getenv("TRIG_PROGRESS")) std::printf("  k %lld: %.2f s\n", (long long)k, gate::seconds() - tk);
        }
        std::printf("fp_trig_large_gate extended: %u grid points 505 .. %lld; sin %llu, cos %llu, tan %llu, atan %llu, asin %llu, "
                    "acos %llu, atan2 %llu cases, tan size_limit %llu, %.2f s\n",
                    points, (long long)cap, (unsigned long long)ext_cases[0], (unsigned long long)ext_cases[1],
                    (unsigned long long)ext_cases[2], (unsigned long long)ext_cases[3], (unsigned long long)ext_cases[4],
                    (unsigned long long)ext_cases[5], (unsigned long long)ext_cases[6], (unsigned long long)ext_limits,
                    gate::seconds() - t0);
        return gate::finish("fp_trig_large_gate");
    }
    for (int64_t k : {505, 600, 777, 1030, 1100, 1600}) {   // (wide at 505, 777, 1100: the gate's 5 s)
        if (slow && k > 777) continue;
        const double tk = gate::seconds();
        cases_k(k, k == 505 || k == 777 || k == 1100);
        if (std::getenv("TRIG_PROGRESS")) std::printf("  k %lld: %.2f s\n", (long long)k, gate::seconds() - tk);
    }
    if (!slow)
        for (int64_t k : {2100, 4096}) identities(k);
    queries();
    std::printf("fp_trig_large_gate: sin %llu, cos %llu, tan %llu, atan %llu cases, tan size_limit %llu, %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)cases[1], (unsigned long long)cases[2],
                (unsigned long long)cases[3], (unsigned long long)limits, gate::seconds() - t0);
    return gate::finish("fp_trig_large_gate");
}
