// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sqrt at any size (api/fp.hpp, plan/fp.hpp; docs/design/fp-large.md step 4): |z - sqrt(x)| < 4 B^L2 decided exactly
// as (Z - 4)^2 < X B^s < (Z + 4)^2 on the integers (the reference products to 500 x 500 limbs, sbn4::mul above, which
// has its own gate). Every method forced (the S kernel to 512, Karp-Markstein on the rsqrt route) at k around the
// route's range, the S kernel's end and the products' tiers up to 65537 limbs, both exponent parities, executed in a
// frame of exactly its quote ending at a PROT_NONE page; a limit of the quote gives the same plan, one byte below a
// smaller step or insufficient needing exactly the quote; x's length short and long against the half-size inverse root
// (h + 3); powers of B (sqrt(x) = B^(e_s - 1/2 ...) and near-powers, all ones; the one-call API with the route, the frame
// rewound, nothing allocated; a frame below the quote: insufficient with z untouched; z normalized within its need and
// nothing written past it; the machine stack within the declared bound.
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
gate::rng R(0x5a7e2604);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 29;
unsigned ran[11];            // per method
unsigned bound_units = 4;    // the bound checked, in units of the grid (short_root: 2; its error < 1 + 2^-62)
unsigned spectra = 0;        // km_spec plans on y's stored spectrum
unsigned ntt48_spectra = 0;   // of them on NTT48's (the middle product's short side)
double worst = 0;            // the largest |z - sqrt(x)| seen, in units of the grid

// x's limbs by pattern: random; all ones (sqrt(x) just below B^e_s at even exponents); 2^63 then zeros; a power of B
// (top limb 1, the rest 0); 1 then random; 1 then all ones; a small random top limb; B - 1 then zeros.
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

// log2 of a nonnegative integer's value (0 for zero), from its top limbs.
double lg(const vec &v) {
    size_t n = v.size();
    while (n && !v[n - 1]) --n;
    if (!n) return -1e9;
    double t = double(v[n - 1]) + (n >= 2 ? double(v[n - 2]) / 18446744073709551616.0 : 0);
    return std::log2(t) + 64.0 * double(n - 1);
}
// |z - sqrt(x)| < 4 B^L2, k = sqrt_need: z = Z B^gz, x = X B^(ex - nx), off = gz - L2 >= 0, Z' = Z B^off; with
// s2 = ex - nx - 2 L2, (Z' - 4)^2 B^max(0, -s2) < X B^max(0, s2) < (Z' + 4)^2 B^max(0, -s2), from Z'^2 and 8 Z', 16.
// Records the worst |Z' - sqrt(x)/u| ~ |Z'^2 - X B^s2| / (2 Z').
void check(const char *what, const limb *z, const fxr &r, const fx &x, int64_t leps) {
    const int64_t nx = sbn4::fp::len(x.ns), n = sbn4::fp::len(r.ns), L2 = (leps - 2) >> 6;
    const int64_t k = sbn4::fp::sqrt_need(x, leps), gz = r.e - n, off = gz - L2;
    CHECK_MSG(n >= 1 && n <= k && z[n - 1] != 0 && !(r.ns & sbn4::fp::sign_bit) && off >= 0,
              "%s: result e %lld n %lld (grid %lld, L2 %lld, k %lld)", what, (long long)r.e, (long long)n, (long long)gz,
              (long long)L2, (long long)k);
    if (n < 1 || off < 0) return;
    const int64_t s2 = x.e - nx - 2 * L2;
    const size_t sz_ = size_t(s2 < 0 ? -s2 : 0), sx = size_t(s2 > 0 ? s2 : 0);
    vec Z(size_t(n + off), 0);
    std::memcpy(Z.data() + off, z, size_t(n) * 8);
    const vec Z2 = product(Z.data(), Z.size(), Z.data(), Z.size());
    const size_t m = std::max(Z2.size() + sz_, size_t(nx) + sx) + 3;
    auto widen = [&](const limb *v, size_t len, size_t limbs, unsigned shift) {   // v B^limbs << shift, m limbs
        vec w(m, 0);
        limb c = 0;
        for (size_t i = 0; i < len; ++i) {
            w[i + limbs] = (v[i] << shift) | c;
            c = shift ? v[i] >> (64 - shift) : 0;
        }
        w[len + limbs] = c;
        return w;
    };
    // (Z' +- u)^2 = Z'^2 +- 2u Z' + u^2, u = bound_units (4 or 2)
    const limb sixteen = limb(bound_units) * bound_units;
    const vec A = widen(Z2.data(), Z2.size(), sz_, 0), E8 = widen(Z.data(), Z.size(), sz_, bound_units == 4 ? 3 : 2),
              C16 = widen(&sixteen, 1, sz_, 0);
    const vec X = widen(x.d, size_t(nx), sx, 0);
    vec hi(m), lo(m), mid(m), t(m);
    oracle::add_n(mid.data(), A.data(), C16.data(), m, 0);                    // Z'^2 + 16
    oracle::add_n(hi.data(), mid.data(), E8.data(), m, 0);                    // (Z' + 4)^2
    const bool neg = oracle::sub_n(lo.data(), mid.data(), E8.data(), m, 0);   // (Z' - 4)^2, negative only for Z' < 4
    const bool ok = !oracle::sub_n(t.data(), hi.data(), X.data(), m, 0) && !std::equal(hi.begin(), hi.end(), X.begin()) &&
                    (neg || oracle::sub_n(t.data(), lo.data(), X.data(), m, 0));
    CHECK_MSG(ok, "%s: |z - sqrt(x)| >= %u B^L2 (nx %lld, k %lld, ex %lld)", what, bound_units, (long long)nx, (long long)k,
              (long long)x.e);
    vec D(m, 0);
    if (oracle::sub_n(D.data(), A.data(), X.data(), m, 0)) {
        limb cc = 1;
        for (size_t i = 0; i < m; ++i) {
            const limb v = ~D[i] + cc;
            cc = cc && v == 0;
            D[i] = v;
        }
    }
    const double err = std::exp2(lg(D) - 1 - lg(Z) - 64.0 * double(sz_));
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
void planned(const fx &b, int64_t leps, fp_method m) {
    using namespace sbn4::plan;
    const int64_t k = sbn4::fp::sqrt_need(b, leps), nb = sbn4::fp::len(b.ns);
    fp_plan p, q;
    const sbn4::status st = fp_sqrt_query_method(k, nb, m, {}, p);
    if (!st.ok()) {
        CHECK_MSG(st.c == sbn4::code::unsupported && ((m == fp_method::s_kernel && k > 512) ||
                                                      (m == fp_method::km_root && (k > sbn4::plan::fp_sqrt_root_max || k <= sbn4::plan::fp_sqrt_root_seed))),
                  "query k %lld: code %d",
                  (long long)k, int(st.c));
        return;
    }
    CHECK(p.frame_bytes <= guard_room && p.method == uint8_t(m) && p.kb == std::min(nb, (k + 6) / 2 + 3));
    gate::guarded<limb> z(static_cast<size_t>(k));
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    const fxr r = fp_sqrt_execute(p, sbn4::exec{f}, z.data(), b);
    CHECK(allocation_watch_stop() == 0 && z.intact() && f.used() == 0);
    char what[96];
    std::snprintf(what, sizeof what, "sqrt method %d k %lld nx %lld", int(m), (long long)k, (long long)nb);
    bound_units = m == fp_method::short_root ? 2 : 4;
    check(what, z.data(), r, b, leps);
    bound_units = 4;
    const sbn4::plan::fp_info d = fp_describe(p);
    CHECK_MSG(d.method == m && (!d.spectra || m == fp_method::km_spec), "describe %s", what);
    spectra += d.spectra != 0;
    ntt48_spectra += d.spectra == uint8_t(sbn4::plan::spectrum_kind::ntt48);
    if (p.frame_bytes) {
        const sbn4::status s2 = fp_sqrt_query_method(k, nb, m, {p.frame_bytes, 1}, q);
        CHECK_MSG(s2.ok() && !std::memcmp(&p, &q, sizeof p), "at the quote: %s", what);
        const sbn4::status s3 = fp_sqrt_query_method(k, nb, m, {p.frame_bytes - 1, 1}, q);
        CHECK_MSG(s3.ok() ? q.frame_bytes <= p.frame_bytes - 1 : s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes,
                  "below the quote: %s (code %d needed %llu)", what, int(s3.c), (unsigned long long)s3.needed);
        if (s3.ok()) {   // the smaller step runs too
            gate::guarded<limb> z3(static_cast<size_t>(k));
            sbn4::frame f3(guard + guard_room - q.frame_bytes, q.frame_bytes);
            const fxr r3 = fp_sqrt_execute(q, sbn4::exec{f3}, z3.data(), b);
            CHECK(z3.intact() && f3.used() == 0);
            check(what, z3.data(), r3, b, leps);
        }
    }
    ++ran[unsigned(m)];
}

// The one-call API; then frames below the routed quote: one byte below, a fit or insufficient; half, insufficient with
// nothing written.
void fresh(const fx &b, int64_t leps) {
    const int64_t k = sbn4::fp::sqrt_need(b, leps);
    gate::guarded<limb> z(static_cast<size_t>(k));
    fxr r{};
    const size_t used = reg.stack().used();
    allocation_watch_start();
    const sbn4::status st = sbn4::fp::sqrt(reg.exec(), r, z.data(), b, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(st.ok() && z.intact() && reg.stack().used() == used, "fresh: status %d", int(st.c));
    char what[64];
    std::snprintf(what, sizeof what, "fresh sqrt k %lld nx %lld", (long long)k, (long long)sbn4::fp::len(b.ns));
    check(what, z.data(), r, b, leps);
    sbn4::plan::fp_plan p;
    CHECK(sbn4::plan::fp_sqrt_query(k, sbn4::fp::len(b.ns), {}, p).ok());
    for (int half = 0; half < 2 && p.frame_bytes; ++half) {
        const uint64_t room = half ? p.frame_bytes / 2 : p.frame_bytes - 1;
        gate::guarded<limb> z2(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) z2.data()[i] = 0x5a5a5a5a5a5a5a5aull;
        sbn4::frame f(guard + guard_room - room, room);
        fxr r2{7, 7};
        const sbn4::status s2 = sbn4::plan::fp_sqrt_fresh(sbn4::exec{f}, r2, z2.data(), b, leps);
        CHECK_MSG((s2.ok() || s2.c == sbn4::code::insufficient) && (s2.ok() || s2.needed > room) && f.used() == 0,
                  "%s at %llu of the quote %llu: code %d needed %llu", what, (unsigned long long)room,
                  (unsigned long long)p.frame_bytes, int(s2.c), (unsigned long long)s2.needed);
        if (s2.ok()) {
            check(what, z2.data(), r2, b, leps);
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
void team_planned(const fx &b, int64_t leps, fp_method m) {
    using namespace sbn4::plan;
    const int64_t k = sbn4::fp::sqrt_need(b, leps), nb = sbn4::fp::len(b.ns);
    fp_plan p;
    if (!fp_sqrt_query_method(k, nb, m, {0, team_w}, p).ok()) return;
    CHECK(p.frame_bytes <= guard_room && p.threads == team_w);
    gate::guarded<limb> z(static_cast<size_t>(k));
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = fp_sqrt_execute(p, sbn4::exec{f, sbn4::team_view{team_t, 0, team_w}}, z.data(), b);
    CHECK(z.intact() && f.used() == 0);
    char what[96];
    std::snprintf(what, sizeof what, "team sqrt method %d k %lld nx %lld", int(m), (long long)k, (long long)nb);
    check(what, z.data(), r, b, leps);
    const fp_info d = fp_describe(p);
    ++team_runs;
    team_spectra += d.spectra && (d.product.width > 1 || d.spectra == uint8_t(sbn4::plan::spectrum_kind::ntt48));
    team_bailey += d.spectra == uint8_t(sbn4::plan::spectrum_kind::ntt48) && d.product.algorithm == sbn4::plan::mul_algorithm::ntt48_bailey;
}

void one(int64_t k, int64_t nb, unsigned pattern, bool all_methods) {
    const int64_t eb = int64_t(R.below(40)) - 20;
    const operand B = make(size_t(nb), eb, pattern, false);
    const int64_t leps = 64 * (((eb + 1) >> 1) - k) + 2 + int64_t(R.below(64));
    if (all_methods)
        for (fp_method m : {fp_method::s_kernel, fp_method::km, fp_method::km_root, fp_method::km_spec}) planned(B.v, leps, m);
    if (nb <= sbn4::plan::fp_short_limbs) planned(B.v, leps, fp_method::short_root);
    fresh(B.v, leps);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;   // address space only; pages commit on demand
    CHECK(reg.create(o).ok());
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan;
    // k: the route's range from 201, the S kernel's end at 512, the products' tiers above; the divisor's length: short
    // (the exact residual at every level), around the top level's n (exact residual up to it), around k + 2 (the
    // window's cut), longer
    const int64_t ks[] = {201, 202, 257, 300, 399, 400, 401, 450, 511, 512, 513, 514, 600, 800, 1019, 1020, 1024, 1500, 3001, 8193,
                          20000, 65537};
    for (int64_t k : ks) {
        if (slow && k > 8193) continue;
        const int64_t n = (k + 6) / 2;
        const int64_t nbs[] = {1, 2, 3, 17, n - 1, n, n + 3, n + 4, k, k + 3, 2 * k + 5};
        for (int64_t nb : nbs) {
            if (k > 3001 && nb != 2 && nb != n + 3 && nb != k + 3) continue;
            for (unsigned pattern = 0; pattern < (k > 3001 ? 2u : 8u); ++pattern)
                one(k, nb, k > 3001 ? pattern * 3 : pattern, k <= 3001 || pattern == 0);
        }
    }
    // the NTT48 range (the middle product's route Flat NTT48 from about 131K): the stored short side
    if (!slow)
        for (int64_t k : {int64_t(131073), int64_t(200001)})
            for (unsigned pattern = 0; pattern < 2; ++pattern) {
                const operand B = make(size_t(k + 2), int64_t(pattern & 1), pattern, false);
                const int64_t leps = 64 * (((B.v.e + 1) >> 1) - k) + 2;
                for (fp_method m : {fp_method::km, fp_method::km_spec}) planned(B.v, leps, m);
            }
    CHECK(slow || ntt48_spectra > 0);
    if (!slow) std::printf("fp_sqrt_large_gate: k 131073, 200001: %u plans on NTT48's stored spectra\n", ntt48_spectra);
    // the stored spectra on a team: forced plans of the team's width
    team_make();
    if (team_t)
        // 2097153: the middle products on Bailey's layout at 4 ranks (theirs from about 1-2M limbs), its stored spectrum there
        for (int64_t k : {int64_t(3001), int64_t(8193), int64_t(20000), int64_t(65537), int64_t(2097153)}) {
            if (slow && k > 8193) continue;
            for (unsigned pattern = 0; pattern < 2; ++pattern) {
                const operand B = make(size_t(k + 2), int64_t(pattern & 1), pattern, false);
                const int64_t leps = 64 * (((B.v.e + 1) >> 1) - k) + 2;
                for (fp_method m : {fp_method::km, fp_method::km_spec}) team_planned(B.v, leps, m);
            }
        }
    // k <= 0: zero
    {
        const operand B = make(600, 0, 0, false);
        vec z(8);
        fxr r{9, 9};
        CHECK(sbn4::fp::sqrt(reg.exec(), r, z.data(), B.v, 64 * 10).ok() && r.e == 0 && r.ns == 0);
    }
    // the machine stack within the declared bound (the S path, the seed, the products' tiers)
    if (!gate::asan && !gate::tsan)
        for (int64_t k : {int64_t(300), int64_t(512), int64_t(513), int64_t(8193), int64_t(65537)}) {
            const operand B = make(size_t(k + 3), 0, 0, false);
            const int64_t leps = 64 * (0 - k) + 2;
            vec z(size_t(k + 8));
            fxr r{};
            const size_t bound = sbn4::spec::fp_sqrt_x.stack_const;
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t peak = gate::on_guarded_stack(bound, [&] { (void)sbn4::fp::sqrt(reg.exec(), r, z.data(), B.v, leps); });
            CHECK_MSG(peak - base <= bound, "sqrt k %lld: stack %zu > %zu", (long long)k, peak - base, bound);
            if (k == 65537) std::printf("fp_sqrt_large_gate: stack at k 65537 %zu B (bound %zu)\n", peak - base, bound);
        }
    CHECK(ran[unsigned(fp_method::s_kernel)] && ran[unsigned(fp_method::km)] && ran[unsigned(fp_method::km_root)] &&
          ran[unsigned(fp_method::km_spec)] && ran[unsigned(fp_method::short_root)] && spectra);
    std::printf("fp_sqrt_large_gate: plans run: S kernel %u, Karp-Markstein %u, on the S roots %u, km_spec %u (%u on stored "
                "spectra), short_root %u; worst |z - sqrt(x)| %.3f units; %.2f s\n", ran[unsigned(fp_method::s_kernel)],
                ran[unsigned(fp_method::km)], ran[unsigned(fp_method::km_root)], ran[unsigned(fp_method::km_spec)], spectra,
                ran[unsigned(fp_method::short_root)], worst, gate::seconds() - t0);
    CHECK(!team_t || team_spectra > 0);
    CHECK(slow || team_w != 4 || team_bailey > 0);
    if (team_t) {
        std::printf("fp_sqrt_large_gate: on a team of %u: %u plans, %u with the stored spectra on the team (%u on Bailey's layout)\n",
                    team_w, team_runs, team_spectra, team_bailey);
        sbn4::team_destroy(team_t);
    }
    return gate::finish("fp_sqrt_large_gate");
}
