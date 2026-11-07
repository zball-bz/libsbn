// SPDX-License-Identifier: LGPL-3.0-or-later
// fp div at any size (api/fp.hpp, plan/fp.hpp; docs/design/fp-large.md step 4): |z - a/b| < 4 B^L2 decided exactly as
// |Z b - a| < 4 b on a common grid (the reference product to 500 x 500 limbs, sbn4::mul above it, which has its own
// gate). Every method forced (the S kernel to 512, Karp-Markstein on the inv route) at k around the route's range, the
// S kernel's end and the products' tiers up to 65537 limbs, executed in a frame of exactly its quote ending at a
// PROT_NONE page; a limit of the quote gives the same plan, one byte below a smaller step or insufficient needing
// exactly the quote; the divisor's length on both sides of the exact residual (nb <= h) and of the window's cut
// (nb >= k + 2); the dividend short, at h, long; powers of B and near-powers, all ones, quotients near B^e_top and near
// B^(e_top - 2) (two zero top limbs); the one-call API with the route, the frame rewound, nothing allocated; a frame
// below the quote: insufficient with z untouched; z normalized within its need and nothing written past it; the
// machine stack within the declared bound. Exponents at the format's ends (contract 04, exponent_edges); `extended`: the
// 1/16-octave grid to 2^19 (extended_run).
#include "api/fp.hpp"
#include "plan/spectrum.hpp"
#include "api/mul.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <sched.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::plan::fp_method;
using vec = std::vector<limb>;
gate::rng R(0xd1726e);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 29;
unsigned ran[11];            // per method
bool floor_exact = false;    // short_div: z the exact floor, 0 <= A B^s2 - Z Bb B^s1 < Bb B^s3
unsigned spectra = 0;        // km_spec plans on y's stored spectrum
unsigned ntt48_spectra = 0;   // of them on NTT48's (the middle product's short side)
double worst = 0;            // the largest |z - a/b| seen, in units of the grid

// A divisor's limbs by pattern: random; all ones (1/b just above a power of B); 2^63 then zeros; a power of B (top limb
// 1, the rest 0: 1/b = B^e_top); 1 then random (just above a power of B); 1 then all ones (just below 2 B^(eb-1)); a
// small random top limb; B - 1 then zeros.
void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        const bool top = i + 1 == n;
        switch (pattern % 8) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = top ? limb(1) << 63 : 0; break;
        case 3: p[i] = top ? 1 : 0; break;
        case 4: p[i] = top ? 1 : R(); break;
        case 5: p[i] = top ? 1 : ~limb(0); break;
        case 6: p[i] = top ? R() >> R.below(64) : R(); break;
        default: p[i] = top ? ~limb(0) : 0; break;
        }
    }
    if (!p[n - 1]) p[n - 1] = 1;
}

vec product(const limb *a, size_t an, const limb *b, size_t bn) {
    vec p(an + bn);
    if (an * bn <= 250000) oracle::mul(p.data(), a, an, b, bn);
    else CHECK(sbn4::mul(reg.exec(), p.data(), a, an, b, bn).ok());
    return p;
}

// log2 of a nonnegative integer's value (very negative for zero), from its top limbs.
double lg(const vec &v) {
    size_t n = v.size();
    while (n && !v[n - 1]) --n;
    if (!n) return -1e9;
    double t = double(v[n - 1]) + (n >= 2 ? double(v[n - 2]) / 18446744073709551616.0 : 0);
    return std::log2(t) + 64.0 * double(n - 1);
}

// |z - a/b| < 4 B^L2, k = div_need: z = Z B^gz, a = A B^ga, b = Bb B^gb (ga = ea - na, gb = eb - nb); on the grid
// g = min(gz + gb, ga, L2 + gb): |Z Bb B^(gz+gb-g) - A B^(ga-g)| < 4 Bb B^(L2+gb-g). Records the worst |.| / (Bb B^..).
void check(const char *what, const limb *z, const fxr &r, const fx &a, const fx &b, int64_t leps) {
    const int64_t na = sbn4::fp::len(a.ns), nb = sbn4::fp::len(b.ns), n = sbn4::fp::len(r.ns), L2 = (leps - 2) >> 6;
    const int64_t k = sbn4::fp::div_need(a, b, leps), gz = n ? r.e - n : L2, ga = a.e - na, gb = b.e - nb;
    const uint64_t sign = (a.ns ^ b.ns) & sbn4::fp::sign_bit;
    // zero (k = 1: |a/b| may be below the bound) is e = ns = 0 and checked as Z = 0 on the grid L2
    CHECK_MSG(n ? n <= k && z[n - 1] != 0 && (r.ns & sbn4::fp::sign_bit) == sign && gz >= L2 : r.e == 0 && r.ns == 0,
              "%s: result e %lld n %lld (grid %lld, L2 %lld, k %lld)", what, (long long)r.e, (long long)n, (long long)gz,
              (long long)L2, (long long)k);
    if (gz < L2) return;
    const int64_t g = std::min({gz + gb, ga, L2 + gb});
    const vec zb = n ? product(z, size_t(n), b.d, size_t(nb)) : vec(size_t(nb), 0);
    const size_t s1 = size_t(gz + gb - g), s2 = size_t(ga - g), s3 = size_t(L2 + gb - g);
    const size_t m = std::max({zb.size() + s1, size_t(na) + s2, size_t(nb) + s3 + 1}) + 1;
    vec P(m, 0), Q(m, 0), D(m, 0), F(m, 0);
    std::memcpy(P.data() + s1, zb.data(), zb.size() * 8);
    std::memcpy(Q.data() + s2, a.d, size_t(na) * 8);
    const bool negative = oracle::sub_n(D.data(), P.data(), Q.data(), m, 0);
    if (floor_exact) CHECK_MSG(negative || std::all_of(D.begin(), D.end(), [](limb v) { return v == 0; }),
                               "%s: z above the floor of a/b (na %lld nb %lld, k %lld)", what, (long long)na, (long long)nb,
                               (long long)k);
    if (negative) {
        limb c = 1;
        for (size_t i = 0; i < m; ++i) {
            const limb v = ~D[i] + c;
            c = c && v == 0;
            D[i] = v;
        }
    }
    limb c = 0;
    for (int64_t i = 0; i < nb; ++i) {   // 4 Bb (the floor: Bb)
        const limb v = b.d[i];
        F[s3 + size_t(i)] = floor_exact ? v : (v << 2) | c;
        c = floor_exact ? 0 : v >> 62;
    }
    F[s3 + size_t(nb)] = c;
    size_t i = m;
    while (i > 0 && D[i - 1] == F[i - 1]) --i;
    const bool ok = i > 0 && D[i - 1] < F[i - 1];
    CHECK_MSG(ok, "%s: |z - a/b| >= %d B^L2 (na %lld nb %lld, k %lld)", what, floor_exact ? 1 : 4, (long long)na,
              (long long)nb, (long long)k);
    const vec Dv(D), Bv(b.d, b.d + nb);
    const double err = std::exp2(lg(Dv) - lg(Bv) - 64.0 * double(s3));
    if (err > worst && err < 1000) worst = err;
}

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

// One forced method: executed in its exact quote; the same plan at that limit; below it a smaller step or insufficient.
void planned(const fx &a, const fx &b, int64_t leps, fp_method m) {
    using namespace sbn4::plan;
    const int64_t k = sbn4::fp::div_need(a, b, leps), nb = sbn4::fp::len(b.ns);
    fp_plan p, q;
    const sbn4::status st = fp_div_query_method(k, nb, m, {}, p);
    if (!st.ok()) {
        CHECK_MSG(st.c == sbn4::code::unsupported && m == fp_method::s_kernel && k > 512, "query k %lld: code %d",
                  (long long)k, int(st.c));
        return;
    }
    CHECK(p.frame_bytes <= guard_room && p.method == uint8_t(m) && p.kb == std::min(nb, k + 2));
    gate::guarded<limb> z(static_cast<size_t>(k));
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    const fxr r = fp_div_execute(p, sbn4::exec{f}, z.data(), a, b);
    CHECK(allocation_watch_stop() == 0 && z.intact() && f.used() == 0);
    char what[96];
    std::snprintf(what, sizeof what, "div method %d k %lld na %lld nb %lld", int(m), (long long)k, (long long)sbn4::fp::len(a.ns), (long long)nb);
    floor_exact = m == fp_method::short_div;
    check(what, z.data(), r, a, b, leps);
    floor_exact = false;
    const sbn4::plan::fp_info d = fp_describe(p);
    CHECK_MSG(d.method == m && (!d.spectra || m == fp_method::km_spec), "describe %s", what);
    spectra += d.spectra != 0;
    ntt48_spectra += d.spectra == uint8_t(sbn4::plan::spectrum_kind::ntt48);
    if (p.frame_bytes) {
        const sbn4::status s2 = fp_div_query_method(k, nb, m, {p.frame_bytes, 1}, q);
        CHECK_MSG(s2.ok() && !std::memcmp(&p, &q, sizeof p), "at the quote: %s", what);
        const sbn4::status s3 = fp_div_query_method(k, nb, m, {p.frame_bytes - 1, 1}, q);
        CHECK_MSG(s3.ok() ? q.frame_bytes <= p.frame_bytes - 1 : s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes,
                  "below the quote: %s (code %d needed %llu)", what, int(s3.c), (unsigned long long)s3.needed);
        if (s3.ok()) {   // the smaller step runs too
            gate::guarded<limb> z3(static_cast<size_t>(k));
            sbn4::frame f3(guard + guard_room - q.frame_bytes, q.frame_bytes);
            const fxr r3 = fp_div_execute(q, sbn4::exec{f3}, z3.data(), a, b);
            CHECK(z3.intact() && f3.used() == 0);
            check(what, z3.data(), r3, a, b, leps);
        }
    }
    ++ran[unsigned(m)];
}

// The one-call API; then frames below the routed quote: one byte below, a fit or insufficient; half, insufficient with
// nothing written.
void fresh(const fx &a, const fx &b, int64_t leps) {
    const int64_t k = sbn4::fp::div_need(a, b, leps);
    gate::guarded<limb> z(static_cast<size_t>(k));
    fxr r{};
    const size_t used = reg.stack().used();
    allocation_watch_start();
    const sbn4::status st = sbn4::fp::div(reg.exec(), r, z.data(), a, b, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(st.ok() && z.intact() && reg.stack().used() == used, "fresh: status %d", int(st.c));
    char what[64];
    std::snprintf(what, sizeof what, "fresh div k %lld na %lld nb %lld", (long long)k, (long long)sbn4::fp::len(a.ns), (long long)sbn4::fp::len(b.ns));
    check(what, z.data(), r, a, b, leps);
    sbn4::plan::fp_plan p;
    CHECK(sbn4::plan::fp_div_query(k, sbn4::fp::len(b.ns), {}, p).ok());
    for (int half = 0; half < 2 && p.frame_bytes; ++half) {
        const uint64_t room = half ? p.frame_bytes / 2 : p.frame_bytes - 1;
        gate::guarded<limb> z2(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) z2.data()[i] = 0x5a5a5a5a5a5a5a5aull;
        sbn4::frame f(guard + guard_room - room, room);
        fxr r2{7, 7};
        const sbn4::status s2 = sbn4::plan::fp_div_fresh(sbn4::exec{f}, r2, z2.data(), a, b, leps);
        CHECK_MSG((s2.ok() || s2.c == sbn4::code::insufficient) && (s2.ok() || s2.needed > room) && f.used() == 0,
                  "%s at %llu of the quote %llu: code %d needed %llu", what, (unsigned long long)room,
                  (unsigned long long)p.frame_bytes, int(s2.c), (unsigned long long)s2.needed);
        if (s2.ok()) {
            check(what, z2.data(), r2, a, b, leps);
        } else {
            bool untouched = r2.e == 7 && r2.ns == 7;
            for (int64_t i = 0; i < k; ++i) untouched &= z2.data()[i] == 0x5a5a5a5a5a5a5a5aull;
            CHECK_MSG(untouched && s2.needed <= p.frame_bytes, "%s below the quote: z touched or needed %llu", what,
                      (unsigned long long)s2.needed);
        }
    }
}


// A team (width 4, or 2 with fewer CPUs; none with one) for the forced plans of a team's width.
sbn4::team *team_t = nullptr;
unsigned team_w = 0, team_runs = 0, team_spectra = 0, team_bailey = 0;
std::vector<uint8_t> team_store;
void team_make() {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    team_w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
    if (!team_w) return;
    cpu_set_t self;   // the caller (rank 0) on the team's first CPU, as the workers are on theirs
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    sbn4::team_options o;
    o.cpus = cpus.data();
    o.width = team_w;
    team_store.resize(sbn4::team_storage_bytes(o));
    CHECK(sbn4::team_prepare(&team_t, o, team_store.data(), team_store.size()).ok());
}

// One forced method with the team's width: executed on the team in a frame of exactly its quote, checked.
void team_planned(const fx &a, const fx &b, int64_t leps, fp_method m) {
    using namespace sbn4::plan;
    const int64_t k = sbn4::fp::div_need(a, b, leps), nb = sbn4::fp::len(b.ns);
    fp_plan p;
    if (!fp_div_query_method(k, nb, m, {0, team_w}, p).ok()) return;
    CHECK(p.frame_bytes <= guard_room && p.threads == team_w);
    gate::guarded<limb> z(static_cast<size_t>(k));
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = fp_div_execute(p, sbn4::exec{f, sbn4::team_view{team_t, 0, team_w}}, z.data(), a, b);
    CHECK(z.intact() && f.used() == 0);
    char what[96];
    std::snprintf(what, sizeof what, "team div method %d k %lld nb %lld", int(m), (long long)k, (long long)nb);
    check(what, z.data(), r, a, b, leps);
    const fp_info d = fp_describe(p);
    ++team_runs;
    team_spectra += d.spectra && (d.product.width > 1 || d.spectra == uint8_t(sbn4::plan::spectrum_kind::ntt48));
    team_bailey += d.spectra == uint8_t(sbn4::plan::spectrum_kind::ntt48) && d.product.algorithm == sbn4::plan::mul_algorithm::ntt48_bailey;
}

void one(int64_t k, int64_t na, int64_t nb, unsigned pattern, bool all_methods) {
    const int64_t ea = int64_t(R.below(40)) - 20, eb = int64_t(R.below(40)) - 20;
    const operand A = make(size_t(na), ea, pattern / 2 + 3 * (pattern & 1), R() & 1), B = make(size_t(nb), eb, pattern, R() & 1);
    const int64_t leps = 64 * (ea - eb + 1 - k) + 2 + int64_t(R.below(64));
    if (all_methods)
        for (fp_method m : {fp_method::s_kernel, fp_method::km, fp_method::km_spec}) planned(A.v, B.v, leps, m);
    if (nb <= sbn4::plan::fp_short_limbs) planned(A.v, B.v, leps, fp_method::short_div);
    fresh(A.v, B.v, leps);
}

// Contract 04 "边界指数" on the planned paths: dividend and divisor at the format's exponent ends and next to them (|e|
// to 2^55; e_top = ea - eb + 1), short, at k and long, the one-call API at k = 300, 513 and 2000 against the exact value;
// leps on the result's scale where contract 04 admits it (|leps| <= 2^61; the rest counted). A k no plan holds: the
// query refuses with the products' registered limit, nothing runs or aborts.
constexpr int64_t M = sbn4::fp::max_exponent;
bool leps_ok(__int128 l) { return l <= sbn4::fp::max_leps && l >= -sbn4::fp::max_leps; }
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
                const int64_t lens[][2] = {{k, k + 2}, {1, 1}, {2 * k + 3, k + 2}, {k + 2, 2}, {1, 2 * k + 5}};
                const operand A = make(size_t(lens[shape % 5][0]), ea, shape + 1, R() & 1);
                const operand B = make(size_t(lens[shape % 5][1]), eb, shape, R() & 1);
                ++shape;
                const __int128 L = __int128(64) * (ea - eb + 1 - k) + 2 + int64_t(R.below(64));
                if (!leps_ok(L)) {
                    ++edge_outside;
                    continue;
                }
                fresh(A.v, B.v, int64_t(L));
                ++edge_cases;
            }
    for (int64_t k : {int64_t(1) << 34, int64_t(1) << 40, int64_t(1) << 50, (int64_t(1) << 56) + 3}) {
        sbn4::plan::fp_plan p;
        const sbn4::status st = sbn4::plan::fp_div_query(k, k + 2, {}, p);
        CHECK_MSG(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit && st.value == 101,
                  "div k %lld: code %d about %d value %u", (long long)k, int(st.c), int(st.about), st.value);
        ++edge_refused;
    }
}

// `extended` (config/extended.json): the 1/16-octave grid of k from 513 to 2^ext_top, the divisor short (2: the short
// division), at h + 1 and at k + 2 (every method there), the dividend at k, h - 1 or 2k + 3, the routed one call at each;
// every fourth point on the team (Karp-Markstein and its stored spectrum); the exponent edges at the top.
constexpr int ext_top = 19;
int extended_run(double t0) {
    team_make();
    unsigned points = 0, team_points = 0;
    for (int i = 145; i <= 16 * ext_top; ++i) {
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5), h = (k + 4) / 2;
        const int64_t nas[] = {k, h - 1, 2 * k + 3};
        unsigned c = unsigned(i);
        for (int64_t nb : {int64_t(2), h + 1, k + 2}) one(k, nas[c++ % 3], nb, unsigned(i) % 8, nb == k + 2);
        if (team_t && i % 4 == 0) {
            const operand A = make(size_t(k + 2), 0, unsigned(i) + 1, false), B = make(size_t(k + 2), 0, unsigned(i), i & 1);
            for (fp_method m : {fp_method::km, fp_method::km_spec}) team_planned(A.v, B.v, 64 * (1 - k) + 2, m);
            ++team_points;
        }
        ++points;
    }
    const int64_t k = int64_t(1) << ext_top;
    for (auto [ea, eb] : {std::pair{M, int64_t(1)}, {-M + 1, int64_t(0)}, {M / 2, -M / 2}}) {
        const operand A = make(size_t(k + 1), ea, 2, false), B = make(size_t(k + 2), eb, 1, true);
        const __int128 L = __int128(64) * (ea - eb + 1 - k) + 2;
        if (leps_ok(L)) fresh(A.v, B.v, int64_t(L)), ++edge_cases;
    }
    CHECK(points == unsigned(16 * ext_top - 144) && edge_cases >= 2 && (!team_t || team_points > 10));
    std::printf("fp_div_large_gate extended: k 513 .. 2^%d (1/16 octave, %u points, %u on a team of %u): plans run km %u, km_spec "
                "%u (%u on NTT48's stored spectra), short_div %u; worst |z - a/b| %.3f units; %.2f s\n", ext_top, points,
                team_points, team_w, ran[unsigned(fp_method::km)], ran[unsigned(fp_method::km_spec)], ntt48_spectra,
                ran[unsigned(fp_method::short_div)], worst, gate::seconds() - t0);
    if (team_t) sbn4::team_destroy(team_t);
    return gate::finish("fp_div_large_gate extended");
}

}  // namespace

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
    // k: the route's range from 201, the S kernel's end at 512, the products' tiers above; the divisor's length: short
    // (the exact residual at every level), around the top level's n (exact residual up to it), around k + 2 (the
    // window's cut), longer
    const int64_t ks[] = {201, 202, 257, 300, 399, 400, 401, 450, 511, 512, 513, 600, 1024, 1500, 3001, 8193, 20000, 65537};
    for (int64_t k : ks) {
        if (slow && k > 8193) continue;
        const int64_t h = (k + 4) / 2;
        const int64_t nbs[] = {1, 2, 3, 17, h - 1, h, h + 1, k + 1, k + 2, k + 3, 2 * k + 5};
        const int64_t nas[] = {1, h - 1, k, 2 * k + 3};
        unsigned c = 0;
        for (int64_t nb : nbs) {
            if (k > 3001 && nb != 2 && nb != h + 1 && nb != k + 2) continue;
            for (unsigned pattern = 0; pattern < (k > 3001 ? 2u : 8u); ++pattern, ++c)
                one(k, nas[c % 4], nb, k > 3001 ? pattern * 3 : pattern, k <= 3001 || pattern == 0);
        }
    }
    // a short divisor in the inline range (api/fp.hpp: the S kernel to k 2, the short division from 3) and long ones: a
    // short (the zero tail), about k, longer (its low limbs dropped)
    {
        unsigned c = 0;
        for (int64_t k : {1, 2, 3, 4, 5, 8, 17, 63, 64, 65, 100, 199, 200, 100001})
            for (int64_t nb : {1, 2})
                for (unsigned pattern = 0; pattern < 8; ++pattern, ++c) {
                    if (k > 200 && (slow || pattern > 2)) continue;
                    const int64_t nas[] = {1, 2, 3, k, k + 1, 3 * k + 5};
                    const int64_t na = nas[c % 6];
                    const int64_t ea = int64_t(R.below(40)) - 20, eb = int64_t(R.below(40)) - 20;
                    const operand A = make(size_t(na), ea, pattern / 2 + 3 * (pattern & 1), R() & 1);
                    const operand B = make(size_t(nb), eb, pattern, R() & 1);
                    const int64_t leps = 64 * (ea - eb + 1 - k) + 2 + int64_t(R.below(64));
                    planned(A.v, B.v, leps, fp_method::short_div);
                    fresh(A.v, B.v, leps);
                }
    }
    // the NTT48 range (the middle product's route Flat NTT48 from about 131K): the stored short side
    if (!slow)
        for (int64_t k : {int64_t(131073), int64_t(200001)})
            for (unsigned pattern = 0; pattern < 2; ++pattern) {
                const operand A = make(size_t(k + 2), 0, pattern + 1, false), B = make(size_t(k + 2), 0, pattern, pattern & 1);
                const int64_t leps = 64 * (1 - k) + 2;
                for (fp_method m : {fp_method::km, fp_method::km_spec}) planned(A.v, B.v, leps, m);
            }
    CHECK(slow || ntt48_spectra > 0);
    if (!slow) std::printf("fp_div_large_gate: k 131073, 200001: %u plans on NTT48's stored spectra\n", ntt48_spectra);
    // the stored spectra on a team: forced plans of the team's width
    team_make();
    if (team_t)
        // 2097153: the middle products on Bailey's layout at 4 ranks (theirs from about 1-2M limbs), its stored spectrum there
        for (int64_t k : {int64_t(3001), int64_t(8193), int64_t(20000), int64_t(65537), int64_t(2097153)}) {
            if (slow && k > 8193) continue;
            for (unsigned pattern = 0; pattern < 2; ++pattern) {
                const operand A = make(size_t(k + 2), 0, pattern + 1, false), B = make(size_t(k + 2), 0, pattern, pattern & 1);
                const int64_t leps = 64 * (1 - k) + 2;
                for (fp_method m : {fp_method::km, fp_method::km_spec}) team_planned(A.v, B.v, leps, m);
            }
        }
    const double te = gate::seconds();
    exponent_edges(slow);
    CHECK(edge_cases > (slow ? 10u : 30u) && edge_refused == 4);   // (slow: a quarter of the pairs)
    std::printf("fp_div_large_gate: exponent edges (|e| to 2^55): %llu calls, %llu outside |leps| <= 2^61 not made, %llu "
                "queries beyond the products refused (101), %.2f s\n", (unsigned long long)edge_cases,
                (unsigned long long)edge_outside, (unsigned long long)edge_refused, gate::seconds() - te);
    // k <= 0: zero
    {
        const operand A = make(600, 0, 1, false), B = make(600, 0, 0, false);
        vec z(8);
        fxr r{9, 9};
        CHECK(sbn4::fp::div(reg.exec(), r, z.data(), A.v, B.v, 64 * 10).ok() && r.e == 0 && r.ns == 0);
    }
    // the machine stack within the declared bound (the S path, the seed, the products' tiers)
    if (!gate::asan && !gate::tsan)
        for (int64_t k : {int64_t(300), int64_t(512), int64_t(513), int64_t(8193), int64_t(65537)}) {
            const operand A = make(size_t(k + 2), 0, 1, false), B = make(size_t(k + 2), 0, 0, false);
            const int64_t leps = 64 * (1 - k) + 2;
            vec z(size_t(k + 8));
            fxr r{};
            const size_t bound = sbn4::spec::fp_div_x.stack_const;
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t peak = gate::on_guarded_stack(bound, [&] { (void)sbn4::fp::div(reg.exec(), r, z.data(), A.v, B.v, leps); });
            CHECK_MSG(peak - base <= bound, "div k %lld: stack %zu > %zu", (long long)k, peak - base, bound);
            if (k == 65537) std::printf("fp_div_large_gate: stack at k 65537 %zu B (bound %zu)\n", peak - base, bound);
        }
    CHECK(ran[unsigned(fp_method::s_kernel)] && ran[unsigned(fp_method::km)] && ran[unsigned(fp_method::km_spec)] &&
          ran[unsigned(fp_method::short_div)] && spectra);
    std::printf("fp_div_large_gate: plans run: S kernel %u, Karp-Markstein %u, km_spec %u (%u on stored spectra), short_div "
                "%u; worst |z - a/b| %.3f units; %.2f s\n", ran[unsigned(fp_method::s_kernel)], ran[unsigned(fp_method::km)],
                ran[unsigned(fp_method::km_spec)], spectra, ran[unsigned(fp_method::short_div)], worst, gate::seconds() - t0);
    CHECK(!team_t || team_spectra > 0);
    CHECK(slow || team_w != 4 || team_bailey > 0);
    if (team_t) {
        std::printf("fp_div_large_gate: on a team of %u: %u plans, %u with the stored spectra on the team (%u on Bailey's layout)\n",
                    team_w, team_runs, team_spectra, team_bailey);
        sbn4::team_destroy(team_t);
    }
    return gate::finish("fp_div_large_gate");
}
