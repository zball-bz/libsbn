// SPDX-License-Identifier: LGPL-3.0-or-later
// fp cbrt at any size (api/fp.hpp, plan/fp.hpp fp_cbrt_*; docs/proofs/fp-cbrt.md section 7): |z - cbrt(x)| < 4 B^L2
// decided exactly as (Z' - 4)^3 < |X| B^s < (Z' + 4)^3 on the integers (the reference products to 500 x 500 limbs,
// sbn4::mul above, which has its own gate), z of x's sign, normalized at k limbs. k from the inline range's end (the S
// kernel) across the S kernel's end (512) to the Newton levels' counts 1..5 (513 .. 6000 limbs), every exponent residue
// mod 3, short and long x, powers of two and all ones; each plan executed in a frame of exactly its quote ending at a
// PROT_NONE page; a limit of the quote gives the same plan, one byte below a smaller one or insufficient needing exactly
// the quote; the one-call API: the frame rewound, nothing allocated; a frame below the quote: insufficient with z
// untouched. Exponents at the format's ends (contract 04, exponent_edges); `extended`: the 1/16-octave grid to 2^19, on a
// team as well (extended_run).
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using vec = std::vector<limb>;
gate::rng R(0x3c6ef372);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 28;
unsigned newton_plans = 0, s_plans = 0, team_plans = 0;
sbn4::team *team_t = nullptr;   // planned() on its first team_w ranks when team_w > 1
unsigned team_w = 1;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        const bool top = i + 1 == n;
        switch (pattern % 6) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = top ? limb(1) << R.below(64) : 0; break;   // a power of two
        case 3: p[i] = top ? 1 : R(); break;
        case 4: p[i] = top ? R() >> R.below(64) : R(); break;
        default: p[i] = top ? ~limb(0) : 0; break;
        }
    }
    if (!p[n - 1]) p[n - 1] = 1;
}

vec product(const vec &a, const vec &b) {
    vec p(a.size() + b.size());
    if (a.size() * b.size() <= 250000) oracle::mul(p.data(), a.data(), a.size(), b.data(), b.size());
    else CHECK(sbn4::mul(reg.exec(), p.data(), a.data(), a.size(), b.data(), b.size()).ok());
    return p;
}
vec shifted(const limb *v, size_t n, size_t limbs, size_t m) {   // v B^limbs on m limbs
    vec w(m, 0);
    std::memcpy(w.data() + limbs, v, n * 8);
    return w;
}
int cmp(const vec &a, const vec &b) {   // equal sizes
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

// |z - cbrt(x)| < 4 B^L2: z = Z B^gz, Z' = Z B^(gz - L2), x = X B^(ex - nx), s3 = ex - nx - 3 L2:
// (Z' - 4)^3 B^max(0, -s3) < X B^max(0, s3) < (Z' + 4)^3 B^max(0, -s3).
void check(const char *what, const limb *z, const fxr &r, const fx &x, int64_t leps) {
    const int64_t nx = sbn4::fp::len(x.ns), n = sbn4::fp::len(r.ns), L2 = (leps - 2) >> 6, k = sbn4::fp::cbrt_need(x, leps);
    const int64_t gz = r.e - n, off = gz - L2;
    CHECK_MSG(n == k && z[n - 1] != 0 && bool(r.ns & sbn4::fp::sign_bit) == bool(x.ns & sbn4::fp::sign_bit) && off == 0,
              "%s: result e %lld n %lld (L2 %lld, k %lld)", what, (long long)r.e, (long long)n, (long long)L2, (long long)k);
    if (n != k || off != 0) return;
    vec Zp(size_t(n) + 1, 0), Zm(size_t(n) + 1, 0);
    std::memcpy(Zp.data(), z, size_t(n) * 8);
    std::memcpy(Zm.data(), z, size_t(n) * 8);
    {   // Zp = Z + 4, Zm = Z - 4 exactly (carry / borrow runs)
        Zp.assign(Zm.begin(), Zm.end());
        limb c = 4;
        for (size_t i = 0; i < Zp.size() && c; ++i) {
            const limb t = Zp[i] + c;
            c = t < c;
            Zp[i] = t;
        }
        c = 4;
        for (size_t i = 0; i < Zm.size() && c; ++i) {
            const limb t = Zm[i];
            Zm[i] = t - c;
            c = t < c;
        }
    }
    const vec P3 = product(product(Zp, Zp), Zp), M3 = product(product(Zm, Zm), Zm);
    const int64_t s3 = x.e - nx - 3 * L2;
    const size_t sz_ = size_t(s3 < 0 ? -s3 : 0), sx = size_t(s3 > 0 ? s3 : 0);
    const size_t m = std::max(P3.size() + sz_, size_t(nx) + sx) + 1;
    const vec X = shifted(x.d, size_t(nx), sx, m), H = shifted(P3.data(), P3.size(), sz_, m),
              Lo = shifted(M3.data(), M3.size(), sz_, m);
    CHECK_MSG(cmp(X, H) < 0 && cmp(Lo, X) < 0, "%s: |z - cbrt(x)| >= 4 B^L2 (nx %lld, k %lld, ex %lld)", what, (long long)nx,
              (long long)k, (long long)x.e);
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
int64_t e_top(int64_t e) { return e + 2 >= 0 ? (e + 2) / 3 : -((-(e + 2) + 2) / 3); }

// The plan at k: executed in its exact quote; the same plan at that limit; below it a smaller one or insufficient.
void planned(const char *what, const fx &x, int64_t k) {
    const int64_t leps = 64 * (e_top(x.e) - k) + 2 + int64_t(R.below(64));
    sbn4::plan::fp_plan p;
    CHECK(sbn4::plan::fp_cbrt_query(k, sbn4::fp::len(x.ns), {0, team_w}, p).ok());
    CHECK(p.frame_bytes <= guard_room);
    (p.method == uint8_t(sbn4::plan::fp_method::newton) ? newton_plans : s_plans)++;
    team_plans += team_w > 1;
    vec z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = sbn4::plan::fp_cbrt_execute(p, sbn4::exec{f, team_w > 1 ? sbn4::team_view{team_t, 0, team_w} : sbn4::team_view{}}, z.data(), x);
    CHECK(f.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    check(what, z.data(), r, x, leps);
    if (p.frame_bytes) {
        sbn4::plan::fp_plan q;
        CHECK(sbn4::plan::fp_cbrt_query(k, sbn4::fp::len(x.ns), {p.frame_bytes, team_w}, q).ok() && q.frame_bytes == p.frame_bytes);
        const sbn4::status s3 = sbn4::plan::fp_cbrt_query(k, sbn4::fp::len(x.ns), {p.frame_bytes - 1, team_w}, q);
        CHECK_MSG(s3.ok() ? q.frame_bytes <= p.frame_bytes - 1 : s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes,
                  "%s: one byte below the quote %llu: code %d needed %llu", what, (unsigned long long)p.frame_bytes,
                  int(s3.c), (unsigned long long)s3.needed);
        if (s3.ok()) {
            vec z3(size_t(k) + 8);
            sbn4::frame f3(guard + guard_room - q.frame_bytes, q.frame_bytes);
            const fxr r3 = sbn4::plan::fp_cbrt_execute(q, sbn4::exec{f3, team_w > 1 ? sbn4::team_view{team_t, 0, team_w} : sbn4::team_view{}},
                                                       z3.data(), x);
            check(what, z3.data(), r3, x, leps);
        }
    }
}

// The one-call API (fp::cbrt): ok in a region's exec, nothing allocated; in a frame below the quote insufficient,
// z untouched, the frame rewound.
void fresh(const char *what, const fx &x, int64_t k) {
    const int64_t leps = 64 * (e_top(x.e) - k) + 2;
    vec z(size_t(k) + 4);
    fxr r{};
    allocation_watch_start();
    const sbn4::status s = sbn4::fp::cbrt(reg.exec(), r, z.data(), x, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK(s.ok());
    if (s.ok()) check(what, z.data(), r, x, leps);
    sbn4::plan::fp_plan p;
    CHECK(sbn4::plan::fp_cbrt_query(k, sbn4::fp::len(x.ns), {0, 1}, p).ok());
    if (!p.frame_bytes) return;
    const uint64_t room = p.frame_bytes / 2;
    vec z2(size_t(k) + 4, 0x77);
    fxr r2{1234, 5678};
    sbn4::frame f(guard + guard_room - room, room);
    const sbn4::status s2 = sbn4::plan::fp_cbrt_fresh(sbn4::exec{f}, r2, z2.data(), x, leps);
    CHECK_MSG((s2.ok() || (s2.c == sbn4::code::insufficient && s2.needed > room && s2.needed <= p.frame_bytes)) &&
                  f.used() == 0,
              "%s at half the quote: code %d needed %llu (quote %llu)", what, int(s2.c), (unsigned long long)s2.needed,
              (unsigned long long)p.frame_bytes);
    if (s2.ok()) check(what, z2.data(), r2, x, leps);
    else CHECK(r2.e == 1234 && r2.ns == 5678 && std::all_of(z2.begin(), z2.end(), [](limb v) { return v == 0x77; }));
}

// Contract 04 "边界指数" on the planned paths: x at the format's exponent ends and next to them (|e| to 2^55, every residue
// mod 3; e_top = ceil(e / 3)), both signs, short, at k and long, planned and the one-call API at k = 300, 513 and 2000
// against the exact value (every leps here within 2^61). A k no plan holds: the query refuses with the products' limit.
constexpr int64_t M = sbn4::fp::max_exponent;
uint64_t edge_cases = 0, edge_refused = 0;
void exponent_edges() {
    const int64_t es[] = {M, M - 1, M - 2, M - 3, M / 2, 1, 0, -1, -2, -3, -4, -M / 2, -M + 3, -M + 2, -M + 1, -M};
    unsigned shape = 0;
    for (int64_t k : {int64_t(300), int64_t(513), int64_t(2000)})
        for (int64_t e : es) {
            const size_t lens[] = {2, size_t(k) + 3, 3 * size_t(k) + 2};
            const operand o = make(lens[shape % 3], e, shape % 6, shape % 2);
            ++shape;
            planned("exponent edge", o.v, k);
            fresh("exponent edge", o.v, k);
            ++edge_cases;
        }
    for (int64_t k : {int64_t(1) << 34, int64_t(1) << 40, int64_t(1) << 50, (int64_t(1) << 55) + 3}) {
        sbn4::plan::fp_plan p;
        const sbn4::status st = sbn4::plan::fp_cbrt_query(k, 3 * k + 2, {}, p);
        CHECK_MSG(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit && st.value == 101,
                  "cbrt k %lld: code %d about %d value %u", (long long)k, int(st.c), int(st.about), st.value);
        ++edge_refused;
    }
}

// `extended` (config/extended.json): the 1/16-octave grid of k from 513 to 2^ext_top, x short, at k + 3 and at 3k + 2,
// every residue mod 3, both signs, planned and (every fourth point) the one call; every fourth point on a team of 4 (2
// with fewer CPUs); the exponent edges at the top.
constexpr int ext_top = 19;
int extended_run(double t0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    std::vector<uint8_t> store;
    const unsigned width = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 1;
    if (width > 1) {
        cpu_set_t self;   // the caller (rank 0) on the team's first CPU
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = width;
        store.resize(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&team_t, o, store.data(), store.size()).ok());
    }
    unsigned points = 0;
    for (int i = 145; i <= 16 * ext_top; ++i) {
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        const size_t lens[] = {2, size_t(k) + 3, 3 * size_t(k) + 2};
        for (unsigned j = 0; j < 3; ++j) {
            const operand o = make(lens[j], int64_t(R.below(30)) - 15 + int64_t(j), unsigned(i + j) % 6, (i + j) % 2);
            planned("extended", o.v, k);
        }
        if (i % 4 == 0) {
            const operand o = make(size_t(k) + 3, 7 + i % 3, unsigned(i) % 6, false);
            fresh("extended", o.v, k);
            if (team_t) {
                team_w = width;
                planned("extended team", o.v, k);
                team_w = 1;
            }
        }
        ++points;
    }
    const int64_t k = int64_t(1) << ext_top;
    for (int64_t e : {M, -M + 1, int64_t(-2)}) {
        const operand o = make(size_t(k) + 3, e, 1, true);
        planned("extended edge", o.v, k), ++edge_cases;
    }
    CHECK(points == unsigned(16 * ext_top - 144) && (!team_t || team_plans > 10));
    std::printf("fp_cbrt_large_gate extended: k 513 .. 2^%d (1/16 octave, %u points): %u Newton plans (%u on a team of %u), "
                "%u S-kernel plans, %.2f s\n", ext_top, points, newton_plans, team_plans, width, s_plans, gate::seconds() - t0);
    if (team_t) sbn4::team_destroy(team_t);
    return gate::finish("fp_cbrt_large_gate extended");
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
    for (int64_t k : {201, 300, 512, 513, 514, 520, 600, 767, 1020, 1021, 1022, 1500, 2040, 2041, 3000, 4100, 6000}) {
        if (slow && k > 1500) continue;
        const unsigned reps = slow ? 2 : k <= 1024 ? 36 : k <= 2100 ? 18 : 6;
        for (unsigned i = 0; i < reps; ++i) {
            const size_t uk = size_t(k);
            const size_t lens[] = {1, 2, uk / 2, uk, 3 * uk + 2, 1 + R.below(3 * uk + 4)};
            const int64_t e = int64_t(R.below(30)) - 15 + int64_t(i % 3);
            const operand o = make(lens[i % 6], e, unsigned(R.below(6)), i % 2);
            planned("plan", o.v, k);
        }
        if (k == 201 || k == 513 || k == 1022 || k == 1500 || k == 3000) {
            const operand o = make(size_t(k) + 3, 7, 1, false);
            fresh("fresh", o.v, k);
        }
    }
    const double te = gate::seconds();
    exponent_edges();
    CHECK(edge_cases == 48 && edge_refused == 4);
    std::printf("fp_cbrt_large_gate: exponent edges (|e| to 2^55, every residue mod 3): %llu planned and one calls, %llu queries "
                "beyond the products refused (101), %.2f s\n", (unsigned long long)edge_cases, (unsigned long long)edge_refused,
                gate::seconds() - te);
    std::printf("fp_cbrt_large_gate: %u Newton plans, %u S-kernel plans, %.2f s\n", newton_plans, s_plans,
                gate::seconds() - t0);
    return gate::finish("fp_cbrt_large_gate");
}
