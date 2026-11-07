// SPDX-License-Identifier: LGPL-3.0-or-later
// fp mul / sqr at any size (api/fp.hpp, plan/fp.hpp; docs/design/fp-large.md step 1): against the exact product of the
// whole operands (the reference product to 2000 x 2000 limbs, sbn4::mul above it, which has its own gate), |z B^L2 - a b|
// < 4 B^L2 decided exactly, and exact equality where fp::mul_exact holds. Every method forced (the S kernel to 512, the
// full product, the middle product's window) on the high shape at k around the route's range, the S kernel's end and
// the products' tiers up to 65537 limbs, executed in a frame of exactly its quote ending at a PROT_NONE page; a limit of
// the quote gives the same plan; short operands (the full shape); squares; the one-call API (sbn4::fp::mul / sqr) with
// the route, the frame rewound, nothing allocated; a frame below the quote gives insufficient with z untouched; z
// normalized within its need and nothing written past it. Exponents at the format's ends (contract 04, exponent_edges);
// `extended`: the 1/16-octave grid to 2^20 (extended_run).
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using vec = std::vector<limb>;
gate::rng R(0xf91a26e);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 29;
unsigned ran[3][2];          // per method: mul, sqr
double worst = 0;            // the largest |error| seen, in units of the grid

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 5) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = i + 1 == n ? limb(1) << 63 : 0; break;   // a power of two
        case 3: p[i] = (i & 1) ? ~limb(0) : R(); break;
        default: p[i] = i + 1 == n ? ~limb(0) : R() >> R.below(64); break;
        }
    }
    if (!p[n - 1]) p[n - 1] = 1;
}

// The exact product of two limb vectors.
vec product(const limb *a, size_t an, const limb *b, size_t bn) {
    vec p(an + bn);
    if (an * bn <= 4000000) oracle::mul(p.data(), a, an, b, bn);
    else CHECK(sbn4::mul(reg.exec(), p.data(), a, an, b, bn).ok());
    return p;
}

// |r - a b| < 4 B^L2 (L2 = floor((leps - 2) / 64)), decided exactly on the exact product's grid g: D = Z - ab with Z the
// result there (the result's grid is never below g); exact: D = 0. Records the worst |D| / B^L2 (its integer part).
void check(const char *what, const limb *z, const fxr &r, const fx &a, const fx &b, int64_t leps, bool exact) {
    const int64_t na = sbn4::fp::len(a.ns), nb = sbn4::fp::len(b.ns), n = sbn4::fp::len(r.ns);
    const int64_t L2 = (leps - 2) >> 6, g = (a.e - na) + (b.e - nb), gz = r.e - n;
    const uint64_t sign = (a.ns ^ b.ns) & sbn4::fp::sign_bit;
    CHECK_MSG(n >= 1 && z[n - 1] != 0 && (r.ns & sbn4::fp::sign_bit) == sign && gz >= g,
              "%s: result e %lld n %lld (grid %lld, product grid %lld)", what, (long long)r.e, (long long)n, (long long)gz,
              (long long)g);
    if (n < 1 || gz < g) return;
    const vec ab = product(a.d, size_t(na), b.d, size_t(nb));
    const size_t off = size_t(gz - g), m = std::max(ab.size(), off + size_t(n)) + 1;
    vec Z(m, 0), P(m, 0), D(m);
    std::memcpy(Z.data() + off, z, size_t(n) * 8);
    std::memcpy(P.data(), ab.data(), ab.size() * 8);
    if (oracle::sub_n(D.data(), Z.data(), P.data(), m, 0)) {   // negative: the magnitude
        limb c = 1;
        for (size_t i = 0; i < m; ++i) {
            const limb v = ~D[i] + c;
            c = c && v == 0;
            D[i] = v;
        }
    }
    const int64_t sh = L2 - g;   // the bound 4 B^L2 is 4 B^sh units of g
    bool ok = true;
    limb lead = 0;
    if (exact || sh < 0) {
        for (size_t i = 0; i < m; ++i) ok &= D[i] == 0;
    } else {
        for (size_t i = size_t(sh) + 1; i < m; ++i) ok &= D[i] == 0;
        lead = size_t(sh) < m ? D[size_t(sh)] : 0;
        ok &= lead <= 3;
    }
    CHECK_MSG(ok, "%s: |z - ab| >= %s (lead %llu)", what, exact || sh < 0 ? "1 (exact)" : "4 B^L2", (unsigned long long)lead);
    if (double(lead) > worst && lead < 1000) worst = double(lead);
}

bool leps_ok(__int128 l) { return l <= sbn4::fp::max_leps && l >= -sbn4::fp::max_leps; }

// An operand: n limbs of the pattern, exponent e, sign.
struct operand {
    vec d;
    fx v;
};
operand make(size_t n, int64_t e, unsigned pattern, bool negative) {
    operand o;
    o.d.resize(n);
    fill(o.d.data(), n, pattern);
    o.v = {o.d.data(), e, uint64_t(n) | (negative ? sbn4::fp::sign_bit : 0)};
    return o;
}

// One forced method on a x b (b = a: a square) at leps: executed in its exact quote; the same plan at that limit.
bool planned(const fx &a, const fx &b, bool square, int64_t leps, sbn4::plan::fp_method m) {
    using namespace sbn4::plan;
    const sbn4::fp::mulshape s = sbn4::fp::mul_shape(a, b, leps);
    fp_plan p, q;
    const sbn4::status st = fp_mul_query_method(s, square, m, {}, p);
    if (!st.ok()) {
        CHECK_MSG(st.c == sbn4::code::unsupported, "query k %lld: code %d", (long long)s.k, int(st.c));
        return false;
    }
    CHECK(p.frame_bytes <= guard_room && p.method == uint8_t(m));
    const int64_t need = sbn4::fp::mul_need(a, b, leps);
    gate::guarded<limb> z(static_cast<size_t>(need));
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    const fxr r = fp_mul_execute(p, sbn4::exec{f}, z.data(), a, b);
    CHECK(allocation_watch_stop() == 0 && z.intact() && f.used() == 0);
    char what[96];
    std::snprintf(what, sizeof what, "%s method %d k %lld (%lld x %lld)", square ? "sqr" : "mul", int(m), (long long)s.k,
                  (long long)s.ka, (long long)s.kb);
    check(what, z.data(), r, a, b, leps, sbn4::fp::mul_exact(a, b, leps));
    const fp_info d = fp_describe(p);
    CHECK_MSG(d.method == m, "describe %s", what);
    if (p.frame_bytes) {   // a limit of exactly the quote: the same plan
        const sbn4::status s2 = fp_mul_query_method(s, square, m, {p.frame_bytes, 1}, q);
        CHECK_MSG(s2.ok() && !std::memcmp(&p, &q, sizeof p), "at the quote: %s", what);
        // below it: a smaller step of the products' budget ladders, or insufficient needing exactly the quote
        const sbn4::status s3 = fp_mul_query_method(s, square, m, {p.frame_bytes - 1, 1}, q);
        CHECK_MSG(s3.ok() ? q.frame_bytes <= p.frame_bytes - 1 : s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes,
                  "below the quote: %s (code %d needed %llu)", what, int(s3.c), (unsigned long long)s3.needed);
    }
    ++ran[unsigned(m)][square];
    return true;
}

// The one-call API with the route; then a frame one byte below the routed quote: insufficient, z untouched.
void fresh(const fx &a, const fx &b, bool square, int64_t leps) {
    const int64_t need = sbn4::fp::mul_need(a, b, leps);
    gate::guarded<limb> z(static_cast<size_t>(need));
    fxr r{};
    const size_t used = reg.stack().used();
    allocation_watch_start();
    const sbn4::status st = square ? sbn4::fp::sqr(reg.exec(), r, z.data(), a, leps) : sbn4::fp::mul(reg.exec(), r, z.data(), a, b, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(st.ok() && z.intact() && reg.stack().used() == used, "fresh: status %d", int(st.c));
    char what[64];
    std::snprintf(what, sizeof what, "fresh %s k %lld", square ? "sqr" : "mul", (long long)sbn4::fp::mul_shape(a, b, leps).k);
    check(what, z.data(), r, a, b, leps, sbn4::fp::mul_exact(a, b, leps));
    sbn4::plan::fp_plan p;
    CHECK(sbn4::plan::fp_mul_query(sbn4::fp::mul_shape(a, b, leps), square, {}, p).ok());
    // Below the routed quote: one byte below, a fit (the quote's alignment slack unused) with a correct result or
    // insufficient; half of it, insufficient with nothing written. Either way the frame rewound.
    for (int half = 0; half < 2 && p.frame_bytes; ++half) {
        const uint64_t room = half ? p.frame_bytes / 2 : p.frame_bytes - 1;
        gate::guarded<limb> z2(static_cast<size_t>(need));
        for (int64_t i = 0; i < need; ++i) z2.data()[i] = 0x5a5a5a5a5a5a5a5aull;
        sbn4::frame f(guard + guard_room - room, room);
        fxr r2{7, 7};
        const sbn4::status s2 = sbn4::plan::fp_mul_fresh(sbn4::exec{f}, r2, z2.data(), a, b, leps, square);
        CHECK_MSG((s2.ok() || s2.c == sbn4::code::insufficient) && (s2.ok() || !half || s2.needed > room) &&
                      (!half || !s2.ok()) && f.used() == 0,
                  "%s at %llu of the quote %llu: code %d needed %llu", what, (unsigned long long)room,
                  (unsigned long long)p.frame_bytes, int(s2.c), (unsigned long long)s2.needed);
        if (s2.ok()) {
            check(what, z2.data(), r2, a, b, leps, sbn4::fp::mul_exact(a, b, leps));
        } else {
            bool untouched = r2.e == 7 && r2.ns == 7;
            for (int64_t i = 0; i < need; ++i) untouched &= z2.data()[i] == 0x5a5a5a5a5a5a5a5aull;
            CHECK_MSG(untouched && s2.needed <= p.frame_bytes, "%s below the quote: z touched or needed %llu", what,
                      (unsigned long long)s2.needed);
        }
    }
}

void high(int64_t k, unsigned pattern, bool square) {
    using sbn4::plan::fp_method;
    const int64_t ea = int64_t(R.below(40)) - 20, eb = int64_t(R.below(40)) - 20;
    const operand A = make(size_t(k) + R.below(3), ea, pattern, R() & 1);
    const operand B = make(size_t(k) + R.below(3), eb, pattern / 5 + 1, R() & 1);
    const fx &b = square ? A.v : B.v;
    const int64_t leps = 64 * (A.v.e + b.e - k) + 2 + int64_t(R.below(64));
    for (fp_method m : {fp_method::s_kernel, fp_method::full, fp_method::middle}) planned(A.v, b, square, leps, m);
    fresh(A.v, b, square, leps);
}

// Contract 04 "边界指数" on the planned paths: operands at the format's exponent ends and next to them (|e| to 2^55), the
// one-call API at k = 300 (the route above the inline range), 513 and 2000, against the exact product; leps on the
// result's scale where contract 04 admits it (|leps| <= 2^61; the rest counted). A product whose k (2^61 bits below a
// top at B^(2^55)) no plan holds: the query refuses with the products' registered limit, nothing runs or aborts.
constexpr int64_t M = sbn4::fp::max_exponent;
uint64_t edge_cases = 0, edge_outside = 0, edge_refused = 0;
void exponent_edges(bool slow) {
    const int64_t es[] = {M, M - 1, M / 2, 1, 0, -M / 2, -M + 1, -M};
    unsigned shape = 0;
    for (int64_t k : {int64_t(300), int64_t(513), int64_t(2000)})
        for (int64_t ea : es)
            for (int64_t eb : es) {
                if ((slow || k > 513) && shape % 4) {
                    ++shape;
                    continue;
                }
                ++shape;
                const size_t na = size_t(k) + (shape % 3 == 1 ? size_t(k) + 5 : R.below(3)), nb = shape % 3 == 2 ? 1 : size_t(k) + R.below(3);
                const operand A = make(na, ea, shape, R() & 1), B = make(nb, eb, shape + 1, R() & 1);
                const __int128 L = __int128(64) * (ea + eb - k) + 2 + int64_t(R.below(64));
                if (!leps_ok(L)) {
                    ++edge_outside;
                    continue;
                }
                fresh(A.v, B.v, false, int64_t(L));
                const __int128 Ls = __int128(64) * (2 * ea - k) + 2 + int64_t(R.below(64));
                if (eb == 0 && leps_ok(Ls)) fresh(A.v, A.v, true, int64_t(Ls)), ++edge_cases;
                ++edge_cases;
            }
    // high shapes (both windows k) the products cannot hold, to the largest k a leps admits (2^61 bits below a top at
    // 2^55 limbs: k about 2^56): refused, nothing aborts
    for (int64_t k : {int64_t(1) << 34, int64_t(1) << 40, int64_t(1) << 50, (int64_t(1) << 56) + 3})
        for (bool square : {false, true}) {
            sbn4::plan::fp_plan p;
            const sbn4::status st = sbn4::plan::fp_mul_query({k, k, k, false}, square, {}, p);
            CHECK_MSG(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit && st.value == 101,
                      "mul k %lld: code %d about %d value %u", (long long)k, int(st.c), int(st.about), st.value);
            ++edge_refused;
        }
}

}  // namespace

// `extended` (config/extended.json): the 1/16-octave grid of k from 513 to 2^20 on the high shape, every method that
// runs there, mul and sqr, two digit patterns, and the exponent edges at its top.
int extended_run(double t0) {
    unsigned points = 0;
    for (int i = 145; i <= 320; ++i) {   // 2^(i/16): 513 .. 2^20
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        for (unsigned pattern = 0; pattern < 2; ++pattern)
            for (bool square : {false, true}) high(k, pattern * 3, square);
        ++points;
    }
    for (int64_t ea : {M, -M + 1, M / 2})
        for (int64_t eb : {int64_t(0), -M / 2}) {
            const int64_t k = 131072;
            const operand A = make(size_t(k) + 1, ea, 0, true), B = make(size_t(k), eb, 3, false);
            const __int128 L = __int128(64) * (ea + eb - k) + 2;
            if (leps_ok(L)) fresh(A.v, B.v, false, int64_t(L)), ++edge_cases;
        }
    CHECK(points == 176 && edge_cases >= 4);
    std::printf("fp_large_gate extended: k 513 .. 2^20 (1/16 octave, %u points): plans run S kernel %u / %u, full %u / %u, "
                "middle %u (mul / sqr); exponent edges at 131072: %llu; worst |z - floor| %.0f units; %.2f s\n", points,
                ran[0][0], ran[0][1], ran[1][0], ran[1][1], ran[2][0], (unsigned long long)edge_cases, worst, gate::seconds() - t0);
    return gate::finish("fp_large_gate extended");
}

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;   // address space only; pages commit on demand
    CHECK(reg.create(o).ok());
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    if (argc > 1 && !std::strcmp(argv[1], "extended")) return extended_run(t0);
    const bool slow = gate::asan || gate::tsan;
    // the high shape: the route's range from 201, the S kernel's end at 512, the products' tiers above
    const int64_t ks[] = {201, 256, 300, 399, 400, 401, 450, 511, 512, 513, 700, 1024, 1500, 3001, 8193, 20000, 65537};
    for (int64_t k : ks) {
        if (slow && k > 8193) continue;
        for (unsigned pattern = 0; pattern < (k > 3001 ? 2u : 5u); ++pattern)
            for (bool square : {false, true}) high(k, pattern, square);
    }
    // the full shape: a short operand (exact when the long one fits the grid), around and above 512
    const int64_t shorts[][3] = {{3, 5000, 5000}, {300, 300, 1000}, {201, 400, 600}, {40, 70000, 70000}, {700, 900, 1700},
                                 {1, 20000, 20001}, {512, 513, 700}};
    for (const auto &sh : shorts) {
        if (slow && sh[1] > 8193) continue;
        const operand A = make(size_t(sh[0]), 3, unsigned(sh[1]), false), B = make(size_t(sh[1]), -5, unsigned(sh[0]) + 2, true);
        const int64_t leps = 64 * (A.v.e + B.v.e - sh[2]) + 2;
        for (auto m : {sbn4::plan::fp_method::s_kernel, sbn4::plan::fp_method::full, sbn4::plan::fp_method::middle})
            planned(A.v, B.v, false, leps, m);
        fresh(A.v, B.v, false, leps);
    }
    // k <= 0 and a zero operand: zero
    {
        const operand A = make(600, 0, 0, false), B = make(600, 0, 1, false);
        vec z(8);
        fxr r{9, 9};
        CHECK(sbn4::fp::mul(reg.exec(), r, z.data(), A.v, B.v, 64 * 10).ok() && r.e == 0 && r.ns == 0);
    }
    // the machine stack of the exec entries within the declared bound (the S path, the products' tiers)
    if (!gate::asan && !gate::tsan)
        for (int64_t k : {int64_t(300), int64_t(512), int64_t(513), int64_t(8193), int64_t(65537)})
            for (bool square : {false, true}) {
                const operand A = make(size_t(k), 0, 0, false), B = make(size_t(k), 0, 1, false);
                const int64_t leps = 64 * (0 - k) + 2;
                vec z(size_t(2 * k + 8));
                fxr r{};
                const size_t bound = square ? sbn4::spec::fp_sqr_x.stack_const : sbn4::spec::fp_mul_x.stack_const;
                const size_t base = gate::on_guarded_stack(1 << 20, [] {});
                const size_t peak = gate::on_guarded_stack(bound, [&] {
                    (void)(square ? sbn4::fp::sqr(reg.exec(), r, z.data(), A.v, leps) : sbn4::fp::mul(reg.exec(), r, z.data(), A.v, B.v, leps));
                });
                CHECK_MSG(peak - base <= bound, "%s k %lld: stack %zu > %zu", square ? "sqr" : "mul", (long long)k, peak - base, bound);
                if (k == 65537 && !square) std::printf("fp_large_gate: stack at k 65537 %zu B (bound %zu)\n", peak - base, bound);
            }
    const double te = gate::seconds();
    exponent_edges(slow);
    CHECK(edge_cases > (slow ? 10u : 50u) && edge_refused == 8);   // (slow: a quarter of the pairs)
    std::printf("fp_large_gate: exponent edges (|e| to 2^55): %llu calls, %llu outside |leps| <= 2^61 not made, %llu queries "
                "beyond the products refused (101), %.2f s\n", (unsigned long long)edge_cases, (unsigned long long)edge_outside,
                (unsigned long long)edge_refused, gate::seconds() - te);
    CHECK(ran[0][0] && ran[0][1] && ran[1][0] && ran[1][1] && ran[2][0]);
    std::printf("fp_large_gate: plans run: S kernel %u / %u, full %u / %u, middle %u (mul / sqr); worst |z - floor| %.0f "
                "units; %.2f s\n", ran[0][0], ran[0][1], ran[1][0], ran[1][1], ran[2][0], worst, gate::seconds() - t0);
    return gate::finish("fp_large_gate");
}
