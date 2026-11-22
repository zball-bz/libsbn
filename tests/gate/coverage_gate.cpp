// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 03 "覆盖" and contract 02 "报价完整": the composite operations on the 1/16-octave grid of sizes, each one
// planned (the query succeeds at every point: every size falls into some route, no hole) and run in a frame of exactly
// its quote that ends at a PROT_NONE page, its result checked independently:
// - division (a of 2n limbs by n; a short quotient, a of n + n/8 by n): q b + r = a modulo two fresh 61-bit primes
//   (tests/support/oracle.hpp) and 0 <= r < b exactly;
// - square root (a of n limbs): s^2 + r = a modulo two primes and 0 <= r <= 2 s exactly;
// - gcd (a of n limbs, b of 15n/16): g divides a and b (exact remainders) and x a + y b = g modulo two primes, which
//   together make g the gcd;
// - radix: format (base 10, exact) of n limbs and parse of its digits back to the same limbs;
// - products (extended: past mul_gate's 70000 limbs): r = a b modulo two primes.
// The gate: division to 2^17 limbs, roots 2^18, gcd 2^15, radix 2^16; `extended NAME` (config/extended.json, one test per operation): on to the
// operation's extended top. Serial (threads 1); the team routes are the team gates'.
#include "api/fp.hpp"
#include "api/radix.hpp"
#include "gen/entries.hpp"
#include "plan/div.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/sqrt.hpp"
#include "series/constant.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

using sbn4::core::limb;
namespace pl = sbn4::plan;
using vec = std::vector<limb>;
gate::rng R(0xc0fe);
uint64_t prime_state = 0xc0fe;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + room, a PROT_NONE page
size_t room = 0;
unsigned points = 0;

sbn4::frame exact_frame(uint64_t bytes) {
    CHECK_MSG(bytes <= room, "a quote of %llu bytes past the guarded room", (unsigned long long)bytes);
    return sbn4::frame(guard + room - bytes, bytes);
}
vec random(size_t n) {
    vec v(n);
    for (auto &w : v) w = R();
    if (R.below(4) == 0)
        for (size_t i = 0; i < n; i += 1 + R.below(8)) v[i] = ~limb(0);   // runs of all ones
    v.back() |= limb(1) << 63;
    return v;
}
size_t norm(const vec &v, size_t n) {
    while (n && !v[n - 1]) --n;
    return n;
}
// x < y as integers (xn, yn limbs)
bool less(const limb *x, size_t xn, const limb *y, size_t yn) {
    while (xn && !x[xn - 1]) --xn;
    while (yn && !y[yn - 1]) --yn;
    if (xn != yn) return xn < yn;
    for (size_t i = xn; i-- > 0;)
        if (x[i] != y[i]) return x[i] < y[i];
    return false;
}
uint64_t mulmod(uint64_t a, uint64_t b, uint64_t p) { return uint64_t((unsigned __int128)a * b % p); }

void division(size_t na, size_t nb) {
    const vec a = random(na), b = random(nb);
    pl::div_plan p;
    if (!pl::div_query(na, nb, pl::residue_want::remainder, {}, p).ok()) {
        CHECK_MSG(false, "div query %zu / %zu", na, nb);
        return;
    }
    vec q(na - nb + 1), r(nb);
    sbn4::frame f = exact_frame(p.frame_bytes);
    pl::div_execute(p, sbn4::exec{f}, q.data(), r.data(), a.data(), b.data());
    bool ok = less(r.data(), nb, b.data(), nb);
    for (int k = 0; k < 2; ++k) {
        const uint64_t pr = oracle::random_prime61(prime_state);
        const uint64_t lhs = (mulmod(oracle::mod_words(q.data(), q.size(), pr), oracle::mod_words(b.data(), nb, pr), pr) +
                              oracle::mod_words(r.data(), nb, pr)) % pr;
        ok = ok && lhs == oracle::mod_words(a.data(), na, pr);
    }
    CHECK_MSG(ok, "div %zu / %zu: q b + r != a or r >= b (method %u)", na, nb, unsigned(p.method));
    ++points;
}

void root(size_t na) {
    const vec a = random(na);
    pl::sqrt_plan p;
    if (!pl::sqrt_query(na, pl::root_want::remainder, {}, p).ok()) {
        CHECK_MSG(false, "sqrt query %zu", na);
        return;
    }
    const size_t m = (na + 1) / 2;
    vec s(m), r(m + 1);
    sbn4::frame f = exact_frame(p.frame_bytes);
    pl::sqrt_execute(p, sbn4::exec{f}, s.data(), r.data(), a.data());
    vec s2(m + 1, 0);   // 2 s
    limb c = 0;
    for (size_t i = 0; i < m; ++i) s2[i] = s[i] << 1 | c, c = s[i] >> 63;
    s2[m] = c;
    bool ok = !less(s2.data(), m + 1, r.data(), m + 1);   // r <= 2 s
    for (int k = 0; k < 2; ++k) {
        const uint64_t pr = oracle::random_prime61(prime_state);
        const uint64_t sm = oracle::mod_words(s.data(), m, pr);
        ok = ok && (mulmod(sm, sm, pr) + oracle::mod_words(r.data(), m + 1, pr)) % pr == oracle::mod_words(a.data(), na, pr);
    }
    CHECK_MSG(ok, "sqrt %zu: s^2 + r != a or r > 2 s (method %u)", na, unsigned(p.method));
    ++points;
}

void gcd(size_t na, size_t nb) {
    const vec a = random(na), b = random(nb);
    pl::gcd_plan p;
    if (!pl::gcdext_query(na, nb, pl::gcdext_x | pl::gcdext_y, {}, p).ok()) {
        CHECK_MSG(false, "gcdext query %zu %zu", na, nb);
        return;
    }
    vec g(std::min(na, nb)), xs(nb + 1), ys(na + 1);
    pl::signed_limbs x{xs.data(), 0, false}, y{ys.data(), 0, false};
    size_t gn;
    {
        sbn4::frame f = exact_frame(p.frame_bytes);
        gn = pl::gcdext_execute(p, sbn4::exec{f}, g.data(), &x, &y, a.data(), b.data());
    }
    bool ok = gn >= 1 && g[gn - 1];
    // g | a, g | b: exact remainders (the division is checked above, against the primes)
    for (const vec *v : {&a, &b}) {
        const size_t vn = norm(*v, v->size());
        if (!ok || vn < gn) continue;
        vec q(vn - gn + 1), r(gn);
        pl::div_plan dp;
        if (!pl::div_query(vn, gn, pl::residue_want::remainder, {}, dp).ok()) {
            ok = false;
            continue;
        }
        sbn4::frame f = exact_frame(dp.frame_bytes);
        pl::div_execute(dp, sbn4::exec{f}, q.data(), r.data(), v->data(), g.data());
        ok = ok && norm(r, gn) == 0;
    }
    // x a + y b = g modulo two primes
    for (int k = 0; k < 2 && ok; ++k) {
        const uint64_t pr = oracle::random_prime61(prime_state);
        auto signed_mod = [&](const pl::signed_limbs &s) {
            const uint64_t v = oracle::mod_words(s.p, s.n, pr);
            return s.negative && v ? pr - v : v;
        };
        const uint64_t lhs = (mulmod(signed_mod(x), oracle::mod_words(a.data(), na, pr), pr) +
                              mulmod(signed_mod(y), oracle::mod_words(b.data(), nb, pr), pr)) % pr;
        ok = lhs == oracle::mod_words(g.data(), gn, pr);
    }
    CHECK_MSG(ok, "gcdext %zu %zu: g not a common divisor, or x a + y b != g", na, nb);
    ++points;
}

void radix(size_t n) {
    const vec m = random(n);
    const sbn4::format_shape fs{10, n, 0, 0, sbn4::radix_mode::exact};
    pl::format_plan fp;
    if (!pl::format_query(fs, nullptr, {}, fp).ok()) {
        CHECK_MSG(false, "format query %zu", n);
        return;
    }
    std::vector<uint8_t> text(fp.layout.bytes);
    {
        sbn4::frame f = exact_frame(fp.frame_bytes);
        (void)pl::format_execute(fp, sbn4::exec{f}, text.data(), m.data());
    }
    const sbn4::parse_shape ps{10, fp.layout.integer_digits, 0, 0};
    pl::parse_plan pp;
    if (!pl::parse_query(ps, nullptr, {}, pp).ok()) {
        CHECK_MSG(false, "parse query %llu digits", (unsigned long long)ps.integer_digits);
        return;
    }
    vec back(pp.limbs + 1, 0);
    uint64_t first_invalid;
    {
        sbn4::frame f = exact_frame(pp.frame_bytes);
        first_invalid = pl::parse_execute(pp, sbn4::exec{f}, back.data(), text.data());
    }
    bool ok = first_invalid == ps.integer_digits && norm(back, back.size()) == n;
    for (size_t i = 0; ok && i < n; ++i) ok = back[i] == m[i];
    CHECK_MSG(ok, "radix %zu limbs: format then parse is not the identity", n);
    ++points;
}

void product(size_t an, size_t bn) {
    const vec a = random(an), b = random(bn);
    pl::mul_plan p;
    if (!pl::mul_query(an, bn, false, {}, p).ok()) {
        CHECK_MSG(false, "mul query %zu x %zu", an, bn);
        return;
    }
    vec r(an + bn);
    sbn4::frame f = exact_frame(p.frame_bytes);
    pl::mul_execute(p, sbn4::exec{f}, r.data(), a.data(), b.data());
    CHECK_MSG(oracle::product_matches(a.data(), an, b.data(), bn, r.data(), an + bn, 2, prime_state),
              "mul %zu x %zu (tier %u)", an, bn, unsigned(p.tier));
    ++points;
}

// Contract 05 "规则覆盖": the queries alone over each operation's whole range at 1/16 octave (cheap: no execution).
// Each must plan, or refuse with a registered limit (subject::size_limit; past the products' tier, 101): anything else
// (another refusal, or insufficient with no memory limit given) is a hole.
unsigned plans = 0, past = 0;
void planned(const char *what, uint64_t n, const sbn4::status &s) {
    ++plans;
    if (s.ok()) return;
    bool registered = false;
    for (const sbn4::spec::limit *l : sbn4::spec::limits) registered |= l->id == s.value;
    CHECK_MSG(s.c == sbn4::code::unsupported && s.about == sbn4::subject::size_limit && registered,
              "%s at %llu: code %d subject %d value %u (no plan, no registered limit)", what, (unsigned long long)n,
              int(s.c), int(s.about), s.value);
    ++past;
}
template <class F> void grid(size_t lo, size_t hi, F &&f);
void rules() {
    static const unsigned step = gate::asan || gate::tsan ? 4 : 1;   // (sanitizers: a quarter octave)
    auto g = [](uint64_t lo, uint64_t hi, auto &&f) {
        for (unsigned j = 0;; j += step) {
            const uint64_t n = uint64_t(double(lo) * __builtin_exp2(j / 16.0) + 0.5);
            if (n > hi) break;
            f(n);
        }
    };
    const pl::mul_limits lim{};
    const uint64_t top = uint64_t(1) << 31;
    g(1, top, [&](uint64_t n) { pl::mul_plan p; planned("mul", n, pl::mul_query(n, n, false, lim, p)); });
    g(1, top, [&](uint64_t n) { pl::mul_plan p; planned("sqr", n, pl::mul_query(n, n, true, lim, p)); });
    g(1, top, [&](uint64_t n) { pl::mul_plan p; planned("mul n x n/7", n, pl::mul_query(n, n / 7 + 1, false, lim, p)); });
    g(1, top, [&](uint64_t n) { pl::mulmid_plan p; planned("mulmid", n, pl::mulmid_query(2 * n, n, lim, p)); });
    g(3, top, [&](uint64_t n) {
        for (auto w : {pl::residue_want::remainder, pl::residue_want::quotient, pl::residue_want::exact}) {
            pl::div_plan p;
            planned("div 2n / n", n, pl::div_query(2 * n, n, w, lim, p));
            planned("div n + n/8 / n", n, pl::div_query(n + n / 8 + 1, n, w, lim, p));
        }
    });
    g(1, 2 * top, [&](uint64_t n) { pl::sqrt_plan p; planned("sqrt", n, pl::sqrt_query(n, pl::root_want::remainder, lim, p)); });
    g(1, top, [&](uint64_t n) {
        pl::gcd_plan p;
        planned("gcd", n, pl::gcd_query(n, n - n / 16, lim, p));
        planned("gcdext", n, pl::gcdext_query(n, n - n / 16, pl::gcdext_x | pl::gcdext_y, lim, p));
        planned("jacobi", n, pl::jacobi_query(n, n - n / 16, lim, p));
    });
    g(1, uint64_t(1) << 29, [&](uint64_t n) {
        for (unsigned base : {10u, 16u, 37u}) {
            pl::format_plan p;
            planned("format", n, pl::format_query({base, n, 0, 0, sbn4::radix_mode::exact}, nullptr, lim, p));
        }
    });
    g(1, uint64_t(1) << 37, [&](uint64_t n) {
        for (unsigned base : {10u, 16u, 37u}) {
            pl::parse_plan p;
            planned("parse", n, pl::parse_query({base, n, 0, 0}, nullptr, lim, p));
        }
    });
    // the fp routes, k from 1 past each one's limit
    static const limb half[1] = {limb(1) << 63};
    const sbn4::fp::fx y{half, 0, 1};
    g(1, top, [&](uint64_t n) {
        const int64_t k = int64_t(n);
        pl::fp_plan p;
        planned("fp mul", n, pl::fp_mul_query({k, k, k, false}, false, lim, p));
        planned("fp inv", n, pl::fp_inv_query(k, k, lim, p));
        planned("fp div", n, pl::fp_div_query(k, k, lim, p));
        planned("fp sqrt", n, pl::fp_sqrt_query(k, k, lim, p));
        planned("fp rsqrt", n, pl::fp_rsqrt_query(k, k, lim, p));
        planned("fp cbrt", n, pl::fp_cbrt_query(k, k, lim, p));
    });
    g(1, uint64_t(1) << 23, [&](uint64_t n) {
        const int64_t k = int64_t(n);
        for (bool m1 : {false, true}) {
            pl::fp_exp_plan e;
            planned("fp exp", n, pl::fp_exp_query(k, m1, lim, e));
            pl::fp_log_plan l;
            planned("fp log", n, pl::fp_log_query(k, m1, lim, l));
        }
        for (int f = 0; f <= 5; ++f) {
            pl::fp_trig_plan t;
            planned("fp trig", n, pl::fp_trig_query(k, pl::fp_trig_fn(f), lim, t));
            pl::fp_hyp_plan h;
            planned("fp hyp", n, pl::fp_hyp_query(k, pl::fp_hyp_fn(f), lim, h));
        }
        pl::fp_root_plan r;
        planned("fp root", n, pl::fp_root_query(k, 3, lim, r));
        pl::fp_pow_plan w;
        planned("fp pow", n, pl::fp_pow_query(k, y, lim, w));
    });
}
// the constants' queries (precision in limbs, to past the products' tier): seconds at large precisions (their series'
// accounts), so the extended layer's (coverage_constants)
void constant_rules() {
    auto g = [](uint64_t lo, uint64_t hi, auto &&f) {
        for (unsigned j = 0;; ++j) {
            const uint64_t n = uint64_t(double(lo) * __builtin_exp2(j / 16.0) + 0.5);
            if (n > hi) break;
            f(n);
        }
    };
    auto cp = std::make_unique<sbn4::series::constant_plan>();
    g(1, uint64_t(1) << 33, [&](uint64_t n) {
        for (auto id : {sbn4::series::constant_id::pi, sbn4::series::constant_id::e, sbn4::series::constant_id::log2,
                        sbn4::series::constant_id::gamma})
            planned("constant", n, sbn4::series::constant_query(id, -64 * int64_t(n), {}, {}, *cp));
    });
}

// the 1/16-octave grid [lo, hi]
template <class F> void grid(size_t lo, size_t hi, F &&f) {
    for (unsigned j = 0;; ++j) {
        const size_t n = size_t(double(lo) * __builtin_exp2(j / 16.0) + 0.5);
        if (n > hi) break;
        f(n);
    }
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const std::string only = argc > 2 ? argv[2] : "";
    room = extended ? size_t(24) << 30 : size_t(1) << 30;
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    void *map = mmap(nullptr, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(map != MAP_FAILED);
    guard = static_cast<uint8_t *>(map);
    mprotect(guard + room, page, PROT_NONE);
    const bool slow = gate::asan || gate::tsan;
    auto want = [&](const char *name) { return only.empty() || only == name; };
    // the gate's range (each operation's gate top), then the extended layer's on top of it
    const size_t D = slow ? 4096 : 1 << 17, S = 2 * D, G = slow ? 1024 : 1 << 15, X = slow ? 2048 : 1 << 16;
    if (!extended) {
        const double tr = gate::seconds();
        rules();
        std::printf("coverage_gate: %u queries over the whole ranges at 1/16 octave, %u refused past a registered limit, %.2f s\n",
                    plans, past, gate::seconds() - tr);
        grid(3, D, [](size_t n) { division(2 * n, n); });
        grid(3, D, [](size_t n) { division(n + n / 8 + 1, n); });
        grid(1, S, [](size_t n) { root(n); });
        grid(1, G, [](size_t n) { gcd(n, n - n / 16); });
        grid(1, X, [](size_t n) { radix(n); });
    } else {
        if (want("div")) grid(D + 1, size_t(1) << 22, [](size_t n) { division(2 * n, n); });
        if (want("div")) grid(D + 1, size_t(1) << 22, [](size_t n) { division(n + n / 8 + 1, n); });
        if (want("sqrt")) grid(S + 1, size_t(1) << 23, [](size_t n) { root(n); });
        if (want("gcd")) grid(G + 1, size_t(1) << 20, [](size_t n) { gcd(n, n - n / 16); });
        if (want("radix")) grid(X + 1, size_t(1) << 21, [](size_t n) { radix(n); });
        if (want("constants")) {
            const double tr = gate::seconds();
            constant_rules();
            std::printf("coverage_gate: %u constant queries at 1/16 octave to 2^33 limbs, %u past a registered limit, %.2f s\n",
                        plans, past, gate::seconds() - tr);
        }
        if (want("mul")) grid(70001, size_t(1) << 23, [](size_t n) { product(n, n); });
        if (want("mul")) grid(70001, size_t(1) << 23, [](size_t n) { product(n, n / 3 + 1); });
    }
    munmap(map, room + page);
    std::printf("coverage_gate%s%s%s: %u grid points planned, run in frames of exactly their quotes, checked, %.2f s\n",
                extended ? " extended" : "", only.empty() ? "" : " ", only.c_str(), points, gate::seconds() - t0);
    return gate::finish("coverage_gate");
}
