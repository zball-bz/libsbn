// SPDX-License-Identifier: LGPL-3.0-or-later
// fp log / log1p above the S tier (plan/flog.hpp, api/fp.hpp; docs/proofs/fp-log.md sections 10-16): against the
// reference of tests/support/exp_ref.hpp with the checks of tests/support/log_checks.hpp (the value on integers, exact
// quotes at PROT_NONE frames, the one-call API). k across the S kernel's end (511), the dioph method's chunk rule
// (1120, 1360) and end (4101), the burst method above (4102) and with a basis (7 primes, 4102):
//   - log: x in [1/2, 1) and [2, 1000), exponents to +-200 limbs (burst: e^n beyond the folded 15), and to +-2^54 limbs
//     by log(x B^m) - log(x) = 64 m log 2 against log 2's series (513),
//     exact prime products and powers of B (the reduction's residual zero: U = V) and one unit off them, near 1 on both sides at depths
//     1, 2, k / 8 and k / 3 - 2 (the chunks from D0, the depth rule's 3/4 at the top limb), the tiny path just past
//     them (log1p's series on x - 1), 1 -+ B^-q exactly (q = 2, k / 3 + 3: the borrow through all of x), long x (3 k
//     limbs);
//   - log1p: [1/2, 1), (-1, -1/2], small x of both signs, x >= 1 and x far above B^k (1 + x = x), the tiny path;
//   - the final division at the plan's shape where the run's own shape needs more than the quote's room (the first k
//     found; the needs are not monotone);
//   - the one-call API (a frame of a short frame's quote runs it); the quote of a short room (one byte) plans within it
//     for every k to 4600 and a sample to the end; the methods' boundaries (dioph to 4101, burst above, the basis within its k) and the end
//     (fp_log_kmax: 3145726), one more unsupported.
#include "plan/slot.hpp"
#include "series/exp_basis.hpp"
#include "support/log_checks.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>

using expchk::guard;
using expchk::guard_room;
using expchk::make;
using expchk::operand;
using expchk::R;
using expchk::setup;
using expref::addb;
using expref::big;
using expref::mulb;
using expref::subb;
using expref::trim;
using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using logchk::fresh;
using logchk::planned;

namespace {

bool slow = false;
// leps for need k on log's (log1p's) top, the grid's offset random in a limb
int64_t leps_k(bool p1, const fx &x, int64_t k) {
    const int64_t top = p1 ? sbn4::fp::log1p_top(x) : sbn4::fp::log_top(x);
    return 64 * (top - k) + 2 + int64_t(R.below(64));
}
// x = 1 + f with j zero limbs under the units (below: 1 - g, x's top j + 1 limbs all ones): log's top -j; n limbs below
operand near_one(size_t n, int64_t j, bool below) {
    operand o;
    o.d.resize(n + size_t(j) + 1);
    for (auto &w : o.d) w = R();
    if (below) {
        for (int64_t i = 0; i <= j; ++i) o.d[o.d.size() - 1 - size_t(i)] = ~limb(0);
        o.d[o.d.size() - 2 - size_t(j)] &= ~(limb(1) << 63);   // (exactly j + 1 all-ones limbs on top: top -j)
        o.v = {o.d.data(), 0, uint64_t(o.d.size())};
    } else {
        o.d.back() = 1;
        for (int64_t i = 0; i < j; ++i) o.d[o.d.size() - 2 - size_t(i)] = 0;
        o.d[o.d.size() - 2 - size_t(j)] |= 1;
        o.v = {o.d.data(), 1, uint64_t(o.d.size())};
    }
    return o;
}
// x = 3^a 7^b 2^(64 s) exactly (the dioph method's primes: the reduction can land on it, U = V), +- one unit at x's
// last limb (unit = 0, 1, -1)
operand prime_product(unsigned a, unsigned b, int64_t s, int unit) {
    big N = a || b ? big{1} : big{0, 1};   // (no primes: B, so that B - 1 is not zero)
    for (unsigned i = 0; i < a; ++i) N = mulb(N, big{3});
    for (unsigned i = 0; i < b; ++i) N = mulb(N, big{7});
    if (unit > 0) N = addb(N, big{1});
    if (unit < 0) N = subb(N, big{1});
    trim(N);
    operand o;
    o.d = N;
    o.v = {o.d.data(), int64_t(o.d.size()) + s, uint64_t(o.d.size())};
    return o;
}

void cases_at(int64_t k, unsigned reps, const sbn4::plan::fp_exp_basis *b = nullptr) {
    const size_t uk = size_t(k);
    for (unsigned i = 0; i < reps; ++i) {
        // log
        operand a = make(uk + 2, 0, R() | limb(1) << 63, false);
        planned(false, a.v, leps_k(false, a.v, k), "[1/2, 1)", b);
        operand c = make(uk + 1, 1, 2 + R.below(998), false);
        planned(false, c.v, leps_k(false, c.v, k), "[2, 1000)", b);
        operand d = make(uk / 2 + 1, int64_t(R.below(401)) - 200, R(), false);
        planned(false, d.v, leps_k(false, d.v, k), "+-200 limbs", b);
        if (i == 0) {
            operand l = make(3 * uk, 0, R() | limb(1) << 63, false);
            planned(false, l.v, leps_k(false, l.v, k), "long", b);
            for (int u = -1; u <= 1; ++u) {
                operand p = prime_product(1 + unsigned(R.below(400)), unsigned(R.below(200)), int64_t(R.below(9)) - 4, u);
                planned(false, p.v, leps_k(false, p.v, k), u ? "prime product +- 1" : "prime product", b);
                operand q = prime_product(0, 0, int64_t(R.below(200)) - 100, u);   // (2^(64 s), +- 1)
                planned(false, q.v, leps_k(false, q.v, k), u ? "B^s +- 1" : "B^s", b);
            }
        }
        for (int64_t j : {int64_t(1), int64_t(2), k / 8, k / 3 - 2}) {
            operand n1 = near_one(uk + 2, j, (i + unsigned(j)) & 1);
            planned(false, n1.v, leps_k(false, n1.v, k), (i + unsigned(j)) & 1 ? "near 1 below" : "near 1 above", b);
        }
        operand t = near_one(uk + 2, k / 3 + 2, i & 1);   // (4 z >= 64 (k + j) + 8: the tiny path)
        planned(false, t.v, leps_k(false, t.v, k), "near 1, tiny", b);
        if (i == 0)   // x = 1 -+ B^-q exactly (1 - x's borrow through all of x's limbs): tiny and not
            for (int64_t q : {int64_t(2), k / 3 + 3})
                for (int below = 0; below < 2; ++below) {
                    big d(size_t(q) + 1, 0);
                    if (below) {
                        for (int64_t j = 0; j < q; ++j) d[size_t(j) + 1] = ~limb(0);
                        d.erase(d.begin());   // (q all-ones limbs: x = 1 - B^-q)
                    } else {
                        d[0] = 1, d[size_t(q)] = 1;   // (x = 1 + B^-q)
                    }
                    const fx x{d.data(), below ? 0 : 1, uint64_t(d.size())};
                    planned(false, x, leps_k(false, x, k), below ? "1 - B^-q" : "1 + B^-q", b);
                }
        // log1p
        operand e = make(uk + 1, 0, R() | limb(1) << 63, i & 1);
        planned(true, e.v, leps_k(true, e.v, k), i & 1 ? "(-1, -1/2]" : "[1/2, 1)", b);
        operand f = make(uk, -int64_t(R.below(3)), R() >> R.below(8), !(i & 1));
        planned(true, f.v, leps_k(true, f.v, k), "small", b);
        operand g = make(uk, -(k / 4), R(), i & 1);
        planned(true, g.v, leps_k(true, g.v, k), "B^-(k/4)", b);
        operand s = make(uk, -(k / 3) - 2, R(), !(i & 1));
        planned(true, s.v, leps_k(true, s.v, k), "tiny", b);
        operand m = make(uk / 2 + 1, 1 + int64_t(R.below(3)), R(), false);
        planned(true, m.v, leps_k(true, m.v, k), "x >= 1", b);
        if (i == 0) {
            operand w = make(4, int64_t(uk) + 10, R(), false);
            planned(true, w.v, leps_k(true, w.v, k), "x >> B^k", b);
        }
    }
}

// huge exponents (the burst method's e^n, the dioph method's q): x1 = x0 B^m, log x1 - log x0 = 64 m log 2 against log
// 2's series (x0's log checked against the reference on a grid 8 bits finer; both by the one-call API). log1p (p1): m > 0
// as log's (m >= k + 2), log1p(x1) - log(x1) = log1p(1 / x1) below B^-m (one unit more); m < 0: x1 tiny, |log1p(x1) - x1| <=
// x1^2 (exp_ref.hpp sum_within)
uint64_t huge_cases[2];
void huge(int64_t k, bool p1) {
    for (int rep = 0; rep < 3; ++rep) {
        // (log1p, m > 0: m >= k + 2, so that log1p(1 / x1) <= B^-m stays below a unit of the scale)
        const int64_t m = rep == 0   ? int64_t(1) << 54
                          : rep == 1 ? -(int64_t(1) << (p1 ? 54 : 40))
                                     : int64_t(R.below(uint64_t(1) << 20)) + (p1 ? k + 2 : 0);
        big d(size_t(k) + 2);
        for (auto &w : d) w = R();
        d.back() = R() | 1;
        if (p1 && m < 0) {   // tiny
            const fx x1{d.data(), 1 + m, uint64_t(d.size()) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            const int64_t leps = 64 * (sbn4::fp::log1p_top(x1) - k) + 2 + int64_t(R.below(64)), L2 = (leps - 2) >> 6;
            std::vector<limb> z1(size_t(sbn4::fp::log1p_need(x1, leps)) + 1);
            fxr r1{};
            CHECK(sbn4::fp::log1p(expchk::reg.exec(), r1, z1.data(), x1, leps).ok());
            std::vector<expref::dyadic> terms{{big(x1.d, x1.d + d.size()), 64 * (x1.e - int64_t(d.size())), bool(x1.ns & sbn4::fp::sign_bit)}},
                errs{{big{1}, 128 * x1.e, false}};
            CHECK_MSG(expref::sum_within(z1.data(), sbn4::fp::len(r1.ns), r1.ns & sbn4::fp::sign_bit, 64 * L2, terms, errs, leps),
                      "log1p huge k %lld m %lld (tiny): |error| >= 2^%lld", (long long)k, (long long)m, (long long)leps);
            ++huge_cases[1];
            continue;
        }
        const fx x0{d.data(), 1, uint64_t(d.size())}, x1{d.data(), 1 + m, uint64_t(d.size())};
        const int64_t leps1 = 64 * ((p1 ? sbn4::fp::log1p_top(x1) : sbn4::fp::log_top(x1)) - k) + 2 + int64_t(R.below(64)),
                      leps0 = leps1 - 8;
        const int64_t n0 = sbn4::fp::log_need(x0, leps0), n1 = p1 ? sbn4::fp::log1p_need(x1, leps1) : sbn4::fp::log_need(x1, leps1);
        std::vector<limb> z0(size_t(n0) + 1), z1(size_t(n1) + 1);
        fxr r0{}, r1{};
        CHECK(sbn4::fp::log(expchk::reg.exec(), r0, z0.data(), x0, leps0).ok() &&
              (p1 ? sbn4::fp::log1p(expchk::reg.exec(), r1, z1.data(), x1, leps1) : sbn4::fp::log(expchk::reg.exec(), r1, z1.data(), x1, leps1)).ok());
        logchk::check(false, z0.data(), r0, x0, leps0, "huge base");
        // |z1 - z0 - 64 m log 2| + 64 |m| err_L + 2^leps0 (+ a unit: log1p(1 / x1)) < 2^leps1 on the scale 2^-F
        const int64_t F = -leps0 + 72;
        int64_t units;
        const big L = logchk::log2_ref(F, units);
        const uint64_t am = uint64_t(m < 0 ? -m : m);
        const big Lm = mulb(L, big{am * 64});
        const int64_t L20 = (leps0 - 2) >> 6, L21 = (leps1 - 2) >> 6;
        auto scaled = [&](const std::vector<limb> &zz, const fxr &r, int64_t L2x) {
            big v(zz.begin(), zz.begin() + sbn4::fp::len(r.ns));
            trim(v);
            return expref::shl(v, 64 * L2x + F);
        };
        const big Z0 = scaled(z0, r0, L20), Z1 = scaled(z1, r1, L21);
        auto sadd = [](big a, bool an, big b, bool bn, bool &rn) {
            if (an == bn) { rn = an; return addb(a, b); }
            if (expref::cmpb(a, b) >= 0) { rn = an; return subb(a, b); }
            rn = bn;
            return subb(b, a);
        };
        const bool n1s = r1.ns & sbn4::fp::sign_bit, n0s = !(r0.ns & sbn4::fp::sign_bit);
        bool vn;
        big V = sadd(Z1, n1s, Z0, n0s, vn);
        V = sadd(V, vn, Lm, m >= 0, vn);
        const big tot = addb(addb(V, mulb(big{limb(units)}, big{am * 64 + 1})), addb(expref::pow2(leps0 + F), big{p1 ? 1u : 0u}));
        CHECK_MSG(expref::cmpb(tot, expref::pow2(leps1 + F)) < 0, "%s huge k %lld m %lld: |error| >= 2^%lld", p1 ? "log1p" : "log",
                  (long long)k, (long long)m, (long long)leps1);
        ++huge_cases[p1];
    }
}

// The extended layer's cases, one class at need k (planned): log 0 [1/2, 1), 1 [2, 1000), 2 exponents +-200, 3 long (3
// k), 4 prime products (+- a unit), 5 B^s (+- a unit), 6 near 1 at depths 1, 2, k / 8, k / 3 - 2, 7 near 1, tiny, 8 1 -+
// B^-q exactly; log1p 9 [1/2, 1) or (-1, -1/2], 10 small, 11 B^-(k/4), 12 tiny, 13 x >= 1, 14 x >> B^k
uint64_t by_class[15];
void case_at(int64_t k, unsigned c, unsigned i) {
    const size_t uk = size_t(k);
    const bool sg = i & 1;
    operand o;
    bool p1 = c >= 9;
    const char *what = "";
    switch (c) {
    case 0: o = make(uk + 2, 0, R() | limb(1) << 63, false), what = "[1/2, 1)"; break;
    case 1: o = make(uk + 1, 1, 2 + R.below(998), false), what = "[2, 1000)"; break;
    case 2: o = make(uk / 2 + 1, int64_t(R.below(401)) - 200, R(), false), what = "+-200 limbs"; break;
    case 3: o = make(3 * uk, 0, R() | limb(1) << 63, false), what = "long"; break;
    case 4: o = prime_product(1 + unsigned(R.below(400)), unsigned(R.below(200)), int64_t(R.below(9)) - 4, int(i % 3) - 1), what = "prime product"; break;
    case 5: o = prime_product(0, 0, int64_t(R.below(200)) - 100, int(i % 3) - 1), what = "B^s"; break;
    case 6: {
        const int64_t js[] = {1, 2, k / 8, k / 3 - 2};
        o = near_one(uk + 2, js[i % 4], sg), what = sg ? "near 1 below" : "near 1 above";
        break;
    }
    case 7: o = near_one(uk + 2, k / 3 + 2, sg), what = "near 1, tiny"; break;
    case 8: {
        const int64_t q = i & 2 ? k / 3 + 3 : 2;
        o.d.assign(size_t(q) + 1, 0);
        if (sg) {
            for (int64_t j = 0; j < q; ++j) o.d[size_t(j) + 1] = ~limb(0);
            o.d.erase(o.d.begin());
        } else {
            o.d[0] = 1, o.d[size_t(q)] = 1;
        }
        o.v = {o.d.data(), sg ? 0 : 1, uint64_t(o.d.size())};
        what = sg ? "1 - B^-q" : "1 + B^-q";
        break;
    }
    case 9: o = make(uk + 1, 0, R() | limb(1) << 63, sg), what = sg ? "(-1, -1/2]" : "[1/2, 1)"; break;
    case 10: o = make(uk, -int64_t(R.below(3)), R() >> R.below(8), !sg), what = "small"; break;
    case 11: o = make(uk, -(k / 4), R(), sg), what = "B^-(k/4)"; break;
    case 12: o = make(uk, -(k / 3) - 2, R(), !sg), what = "tiny"; break;
    case 13: o = make(uk / 2 + 1, 1 + int64_t(R.below(3)), R(), false), what = "x >= 1"; break;
    default: o = make(4, int64_t(uk) + 10, R(), false), what = "x >> B^k"; break;
    }
    planned(p1, o.v, leps_k(p1, o.v, k), what);
    ++by_class[c];
}

uint8_t method_of(bool p1, int64_t k, const sbn4::plan::fp_exp_basis *b = nullptr) {
    sbn4::plan::fp_log_plan p;
    CHECK(sbn4::plan::fp_log_query(k, p1, {0, 1}, p, sbn4::plan::default_tuning(), b).ok());
    return p.method;
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    setup();
    slow = gate::asan || gate::tsan || SBN4_CHECKED;
    if (argc > 1 && !std::strcmp(argv[1], "extended")) {
        // the 1/16-octave grid from 512 to 2^14: three log and three log1p cases a point, the classes rotated (every
        // class within three points); huge exponents (log and log1p) at the methods' ends and above
        unsigned ki = 0;
        for (int i = 144; i <= 224; ++i, ++ki) {
            const int64_t k = std::max<int64_t>(512, int64_t(std::exp2(double(i) / 16.0) + 0.5));
            if (std::getenv("LOG_PROGRESS")) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
            for (unsigned j = 0; j < 3; ++j) {
                case_at(k, (3 * ki + j) % 9, ki + j);
                case_at(k, 9 + (3 * ki + j) % 6, ki + j);
            }
        }
        for (int64_t k : {1021, 4101, 4102, 8192, 16384})
            for (bool p1 : {false, true}) huge(k, p1);
        std::printf("fp_log_large_gate extended: log worst |error| / 2^leps %.3f, log1p %.3f, %llu on the interval check; by "
                    "class", logchk::worst[0], logchk::worst[1], (unsigned long long)logchk::wide_cases);
        for (uint64_t c : by_class) std::printf(" %llu", (unsigned long long)c);
        std::printf("; huge exponents: log %llu, log1p %llu; %.2f s\n", (unsigned long long)huge_cases[0],
                    (unsigned long long)huge_cases[1], gate::seconds() - t0);
        for (uint64_t c : by_class) CHECK(c > 0);
        CHECK(huge_cases[0] >= 10 && huge_cases[1] >= 10);
        return gate::finish("fp_log_large_extended");
    }
    for (int64_t k : {512, 513, 1021, 1121, 1361, 2049, 4101, 4102}) {
        if (slow && k > 1400) continue;
        if (gate::tsan && k > 1100) continue;   // (TSan: about 2 times ASan's time)
        const double tk = gate::seconds();
        cases_at(k, k == 512 || k > 1400 ? 1 : 2);   // (512 and 513: the same route)
        if (std::getenv("LOG_PROGRESS")) std::printf("  k %lld: %.2f s\n", (long long)k, gate::seconds() - tk);
    }
    for (bool p1 : {false, true}) huge(513, p1);   // (the burst method's e^n by the +-200 limbs above)
    // the final division at the plan's shape (docs/proofs/fp-log.md 15): near 1 above (j zero limbs, the dioph method
    // without chunks to 1120 limbs) the run divides t at k + 1 quotient limbs over cap = k + 4 + j; the plan quotes Wd + 4
    // over 4 k / 3 + 6. Where that shape needs more than the quote's room, the division runs at the plan's shape.
    {
        bool found = false;
        const sbn4::plan::mul_rule rule{&sbn4::plan::default_tuning(), 1, false};
        for (int64_t k = 512; k <= 1100 && !found; ++k) {
            const int64_t W = 4 * k / 3 + 3, cap = W + 3;
            sbn4::plan::fp_plan d{};
            CHECK(sbn4::plan::fp_div_query(W + 4, cap, {0, 1}, d).ok());
            const uint64_t room =
                std::max<uint64_t>(sbn4::plan::slot_bytes(sbn4::plan::slot_of(size_t(cap), size_t(cap), rule)), d.frame_bytes);
            for (int64_t j = 1; j < k / 3 - 1 && k + 1 + j <= 1120 && !found; ++j) {
                CHECK(sbn4::plan::fp_div_query(k + 1, k + 4 + j, {0, 1}, d).ok());
                if (d.frame_bytes <= room) continue;
                found = true;
                std::printf("fp_log_large_gate: log k %lld near 1 (j %lld): its division needs %llu B, the room %llu B: at the "
                            "plan's shape\n", (long long)k, (long long)j, (unsigned long long)d.frame_bytes,
                            (unsigned long long)room);
                for (int i = 0; i < 2; ++i) {
                    operand o = near_one(size_t(k) + 8 + size_t(j), j, false);
                    o.d[o.d.size() - 2 - size_t(j)] = R() >> 2 | 1;   // (|l| < 3/4 B^-j: the chunks' depth j)
                    const int64_t leps = 64 * (sbn4::fp::log_top(o.v) - k) + 2;
                    CHECK(sbn4::fp::log_need(o.v, leps) == k);
                    planned(false, o.v, leps, "the plan's shape");
                }
            }
        }
        if (!found) std::printf("fp_log_large_gate: no near-1 division above the room to 1100 limbs\n");
    }
    // a basis (7 primes) above the prime logs
    {
        namespace se = sbn4::series;
        se::exp_basis_plan bp{};
        CHECK(se::exp_basis_query(7, 4500, {0, 1}, bp).ok() && bp.frame_bytes <= guard_room);
        limb *block = static_cast<limb *>(std::aligned_alloc(64, (bp.bytes + 63) & ~uint64_t(63)));
        sbn4::frame f(guard + guard_room - bp.frame_bytes, bp.frame_bytes);
        se::exp_basis_build(bp, sbn4::exec{f}, block);
        sbn4::plan::fp_exp_basis v{};
        CHECK(sbn4::plan::fp_exp_basis_open(block, bp.bytes, v).ok());
        CHECK(method_of(false, 4102, &v) == uint8_t(sbn4::plan::fp_log_method::basis) &&
              method_of(false, 4501, &v) == uint8_t(sbn4::plan::fp_log_method::burst) &&
              method_of(false, 4101, &v) == uint8_t(sbn4::plan::fp_log_method::dioph));
        if (!slow) cases_at(4102, 1, &v);
        operand a = make(4400, 0, R() | limb(1) << 63, false);
        fresh(false, a.v, leps_k(false, a.v, 4400), "fresh, the basis", &v);
        std::free(block);
    }
    for (int64_t k : {513, 2049}) {
        if (slow && k > 1400) continue;
        for (int p1 = 0; p1 < 2; ++p1) {
            operand a = make(size_t(k) + 1, 0, R() | limb(1) << 63, false);
            fresh(p1, a.v, leps_k(p1, a.v, k), "fresh");
        }
    }
    {
        const double tq = gate::seconds();
        for (int p1 = 0; p1 < 2; ++p1)
            expchk::short_quotes(p1 ? "log1p" : "log", 512, 4600, sbn4::plan::fp_log_kmax(),
                                 [&](int64_t k, uint64_t room, uint64_t &fb) {
                                     sbn4::plan::fp_log_plan p;
                                     const sbn4::status st = sbn4::plan::fp_log_query(k, p1, {room, 1}, p);
                                     fb = p.frame_bytes;
                                     return st;
                                 });
        std::printf("fp_log_large_gate: short-room quotes %.2f s\n", gate::seconds() - tq);
    }
    // the methods: S kernel to 511, dioph to 4101, burst above to fp_log_kmax, unsupported beyond
    for (int p1 = 0; p1 < 2; ++p1) {
        CHECK(sbn4::plan::fp_log_dioph_max() == 4101 && sbn4::plan::fp_log_kmax() == 3145726);
        CHECK(method_of(p1, 511) == uint8_t(sbn4::plan::fp_log_method::s_kernel));
        CHECK(method_of(p1, 512) == uint8_t(sbn4::plan::fp_log_method::dioph));
        CHECK(method_of(p1, 4101) == uint8_t(sbn4::plan::fp_log_method::dioph));
        CHECK(method_of(p1, 4102) == uint8_t(sbn4::plan::fp_log_method::burst));
        CHECK(method_of(p1, 3145726) == uint8_t(sbn4::plan::fp_log_method::burst));
        sbn4::plan::fp_log_plan p;
        const sbn4::status s = sbn4::plan::fp_log_query(3145727, p1, {0, 1}, p);
        CHECK(s.c == sbn4::code::unsupported && s.about == sbn4::subject::size_limit && s.limit == 3145726);
    }
    std::printf("fp_log_large_gate: log worst |error| / 2^leps %.3f, log1p %.3f, %llu on the interval check, %.2f s\n",
                logchk::worst[0], logchk::worst[1], (unsigned long long)logchk::wide_cases, gate::seconds() - t0);
    return gate::finish("fp_log_large_gate");
}
