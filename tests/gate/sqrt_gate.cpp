// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer square root (api/sqrt.hpp, plan/sqrt.hpp; docs/design/sqrt.md): s^2 + r = a and 0 <= r <= 2 s decided exactly
// (the reference product to 500-limb roots, above by residues modulo two fresh 61-bit primes, and r <= 2 s limb by
// limb); every method forced (word to four limbs, single at every length) with every residue (the rule's, low, a ring) on
// both sides of the ring's bound, the dispatch's choice too, an NTT48 ring where no PQ16 shape holds it; a random (every
// fill pattern: all ones is B^(2m) - 1, whose nearest integer root B^m carries; powers of B), squares t^2 (sqrtexact),
// t^2 - 1 and t^2 + 2 t (the largest remainders), t^2 +- d for d below B^j (from the guard limb's undecided band to
// beyond it: the residue settles); sqrt and sqrtexact against sqrtrem's s; each plan executed in a frame of exactly its
// quote ending at a PROT_NONE page, nothing allocated, the frame rewound; a limit one byte below the quote: insufficient
// needing exactly it; the one-call API with top zero limbs; plans on a team of 4 (2 with fewer CPUs); the checker caught
// a perturbed root and remainder on every case (mutation).
#include "api/mul.hpp"
#include "api/sqrt.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <sched.h>
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::plan::root_want;
using sbn4::plan::sqrt_method;
using vec = std::vector<limb>;
gate::rng R(0x5917);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 29;
uint64_t prime_state = 0x5eed;
unsigned ran[2], rings, ntts, nears, exacts, mutations, cases;
sbn4::team *team_t = nullptr;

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

vec square(const vec &t) {
    vec p(2 * t.size());
    if (t.size() <= 500) oracle::mul(p.data(), t.data(), t.size(), t.data(), t.size());
    else CHECK(sbn4::sqr(reg.exec(), p.data(), t.data(), t.size()).ok());
    return p;
}

// r <= 2 s (r of m + 1 limbs, s of m).
bool bounded(const limb *s, size_t m, const limb *r) {
    vec t(m + 1);
    t[m] = oracle::add_n(t.data(), s, s, m, 0);
    for (size_t i = m + 1; i-- > 0;)
        if (r[i] != t[i]) return r[i] < t[i];
    return true;
}

// s^2 + r = a (s of m limbs, r of m + 1, a of na <= 2 m).
bool reconstructs(const limb *a, size_t na, const limb *s, size_t m, const limb *r) {
    if (m <= 500) {
        vec P(2 * m + 1, 0);
        oracle::mul(P.data(), s, m, s, m);
        limb c = oracle::add_n(P.data(), P.data(), r, m + 1, 0);
        for (size_t i = m + 1; c && i < P.size(); ++i) c = (++P[i] == 0);
        if (c) return false;
        for (size_t i = 0; i < P.size(); ++i)
            if (P[i] != (i < na ? a[i] : 0)) return false;
        return true;
    }
    for (int k = 0; k < 2; ++k) {
        const uint64_t p = oracle::random_prime61(prime_state), sp = oracle::mod_words(s, m, p);
        const unsigned __int128 l = (unsigned __int128)sp * sp + oracle::mod_words(r, m + 1, p);
        if (uint64_t(l % p) != oracle::mod_words(a, na, p)) return false;
    }
    return true;
}
bool valid(const limb *a, size_t na, const limb *s, size_t m, const limb *r) {
    return bounded(s, m, r) && reconstructs(a, na, s, m, r);
}

// The checker must reject s + 1 with r and s with r + 1.
void mutation(const limb *a, size_t na, const limb *s, size_t m, const limb *r) {
    vec s1(s, s + m), r1(r, r + m + 1);
    for (size_t i = 0; i < m && ++s1[i] == 0; ++i) {}
    CHECK_MSG(!valid(a, na, s1.data(), m, r), "mutation: s + 1 passed (na %zu)", na);
    for (size_t i = 0; i <= m && ++r1[i] == 0; ++i) {}
    CHECK_MSG(!valid(a, na, s, m, r1.data()), "mutation: r + 1 passed (na %zu)", na);
    ++mutations;
}

// One forced plan in a frame of exactly its quote; the quote's limit checks.
bool planned(const vec &a, root_want want, sqrt_method m, vec &s, vec &r, unsigned width = 1, int residue = -1) {
    using namespace sbn4::plan;
    const size_t na = a.size(), sm = (na + 1) / 2;
    sqrt_plan p, p2;
    const sbn4::status st = sqrt_query_method(na, want, m, {0, width}, p, default_tuning(), residue);
    if (!st.ok()) {
        CHECK_MSG(st.c == sbn4::code::unsupported, "query na %zu method %d: code %d", na, int(m), int(st.c));
        return false;
    }
    CHECK(p.frame_bytes <= guard_room && p.method == uint8_t(m));
    gate::guarded<limb> gs(sm), gr(sm + 1);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    sqrt_execute(p, width > 1 ? sbn4::exec{f, sbn4::team_view{team_t, 0, width}} : sbn4::exec{f}, gs.data(),
                 want == root_want::remainder ? gr.data() : nullptr, a.data());
    CHECK(allocation_watch_stop() == 0 && gs.intact() && gr.intact() && f.used() == 0);
    s.assign(gs.data(), gs.data() + sm);
    r.assign(gr.data(), gr.data() + sm + 1);
    if (p.frame_bytes) {
        const sbn4::status s2 = sqrt_query_method(na, want, m, {p.frame_bytes, width}, p2, default_tuning(), residue);
        CHECK_MSG(s2.ok() && !std::memcmp(&p, &p2, sizeof p), "at the quote: na %zu method %d", na, int(m));
        const sbn4::status s3 = sqrt_query_method(na, want, m, {p.frame_bytes - 1, width}, p2, default_tuning(), residue);
        CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "below the quote: na %zu method %d", na,
                  int(m));
    }
    const sqrt_info d = sqrt_describe(p);
    rings += d.residue == residue_kind::ring;
    ntts += d.residue == residue_kind::ntt48_ring;
    ++ran[unsigned(m)];
    return true;
}

// Every method and residue (or the dispatch's alone) on one a; sqrt and sqrtexact (a square) against sqrtrem's s.
void one(const vec &a, bool square, bool all, unsigned width = 1) {
    using namespace sbn4::plan;
    const size_t na = a.size(), m = (na + 1) / 2;
    if (!na || !a.back()) return;
    ++cases;
    vec s0, r0, s, r;
    bool have = false;
    const sqrt_method mine = sqrt_method_for(na);
    for (sqrt_method meth : {sqrt_method::word, sqrt_method::single})
        for (int res : {-1, 0, 1}) {
            if (!all && (meth != mine || res >= 0)) continue;
            if (res >= 0 && meth != sqrt_method::single) continue;
            if (!planned(a, root_want::remainder, meth, s, r, width, res)) continue;
            char what[96];
            std::snprintf(what, sizeof what, "sqrtrem %s residue %d na %zu", sqrt_method_name(meth), res, na);
            const bool ok = valid(a.data(), na, s.data(), m, r.data());
            CHECK_MSG(ok, "%s", what);
            if (!have && ok) {
                s0 = s, r0 = r, have = true;
                mutation(a.data(), na, s.data(), m, r.data());
            }
            if (have) CHECK_MSG(s == s0 && r == r0, "%s: differs", what);
            if (planned(a, root_want::root, meth, s, r, width, res)) CHECK_MSG(s == s0, "sqrt %s", what);
            if (square && res < 0 && planned(a, root_want::exact, meth, s, r, width, res)) {
                CHECK_MSG(s == s0, "sqrtexact %s", what);
                ++exacts;
            }
        }
    if (!have || width > 1) return;
    // the one-call API, with one and two top zero limbs
    for (size_t z = 1; z <= 2; ++z) {
        vec az(a);
        az.resize(na + z, 0);
        const size_t mz = (na + z + 1) / 2;
        vec sz(mz, 0x5a5a), rz(mz + 1, 0x5a5a);
        const size_t used = reg.stack().used();
        allocation_watch_start();
        const sbn4::status st = sbn4::sqrtrem(reg.exec(), sz.data(), rz.data(), az.data(), az.size());
        CHECK(allocation_watch_stop() == 0 && reg.stack().used() == used);
        bool same = st.ok() && std::equal(s0.begin(), s0.end(), sz.begin()) && std::equal(r0.begin(), r0.end(), rz.begin());
        for (size_t i = m; i < mz; ++i) same = same && !sz[i] && !rz[i + 1];
        CHECK_MSG(same, "fresh sqrtrem na %zu + %zu", na, z);
    }
    vec ss(m);
    CHECK_MSG(sbn4::sqrt(reg.exec(), ss.data(), a.data(), na).ok() && ss == s0, "fresh sqrt na %zu", na);
    if (square)
        CHECK_MSG(sbn4::sqrtexact(reg.exec(), ss.data(), a.data(), na).ok() && ss == s0, "fresh sqrtexact na %zu", na);
}

// a = t^2 + d (kind 0: d = 0; 1: d < B^j; 2: -d, d < B^j <= t; 3: -1; 4: 2 t), t of mt limbs.
vec near_square(const vec &t, unsigned kind, size_t j) {
    const size_t mt = t.size();
    vec a = square(t);
    a.push_back(0);
    vec d(a.size(), 0);
    if (kind == 1 || kind == 2) {
        j = kind == 2 ? std::min(j, mt - 1) : std::min(j, mt);
        for (size_t i = 0; i < j; ++i) d[i] = R();
        if (j) d[j - 1] >>= R.below(64);
        if (std::all_of(d.begin(), d.end(), [](limb v) { return !v; })) d[0] = 1;
    } else if (kind == 3) {
        d[0] = 1;
    } else if (kind == 4) {
        d[mt] = oracle::add_n(d.data(), t.data(), t.data(), mt, 0);
    }
    if (kind == 2 || kind == 3) oracle::sub_n(a.data(), a.data(), d.data(), a.size(), 0);
    else oracle::add_n(a.data(), a.data(), d.data(), a.size(), 0);
    while (!a.empty() && !a.back()) a.pop_back();
    ++nears;
    return a;
}

void shape(size_t na, unsigned pattern, bool all, unsigned width = 1, bool light = false) {
    vec a(na);
    fill(a.data(), na, pattern);
    one(a, false, all, width);
    const size_t mt = (na + 1) / 2;
    vec t(mt);
    fill(t.data(), mt, pattern / 2 + 3 * (pattern & 1));
    one(near_square(t, 0, 0), true, all, width);
    if (light) {
        one(near_square(t, 3, 0), false, all, width);
        return;
    }
    for (unsigned kind = 1; kind <= 4; ++kind)
        for (size_t j : {size_t(1), mt / 2, mt - 1, mt})
            if (j && (j == 1 || kind <= 2)) one(near_square(t, kind, j), false, all, width);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan;
    using sbn4::plan::sqrt_ring_min;
    // the word: every 128-bit square neighbourhood class against the 64-bit grid (TSan: a tenth of the random ones;
    // its planned calls take about 6 times ASan's time)
    for (int i = 0; i < (gate::tsan ? 2000 : 20000); ++i) {
        const limb t = i < 64 ? limb(1) << i : i < 128 ? (limb(2) << (i - 64)) - 1 : R() >> R.below(64);
        if (!t) continue;
        const unsigned __int128 sq = (unsigned __int128)t * t;
        for (int dd = -2; dd <= 2; ++dd) {
            const unsigned __int128 x = sq + (unsigned __int128)(__int128)dd;
            if (dd < 0 && sq < unsigned(-dd)) continue;
            vec a{limb(x), limb(x >> 64)};
            while (!a.empty() && !a.back()) a.pop_back();
            if (a.empty()) continue;
            vec s, r;
            CHECK(planned(a, root_want::remainder, sqrt_method::word, s, r));
            CHECK_MSG(valid(a.data(), a.size(), s.data(), 1, r.data()), "word t %llu dd %d", (unsigned long long)t, dd);
        }
    }
    // two-limb roots (the word method on 3 and 4 limbs): t^2 - 2 .. t^2 + 2 and t^2 + 2 t, t of two limbs (powers of two,
    // all ones, random; a top limb of any width), against single
    for (int i = 0; i < (gate::tsan ? 400 : 4000); ++i) {
        const limb t1 = i < 64 ? limb(1) << i : i < 128 ? (limb(2) << (i - 64)) - 1 : R() >> R.below(64);
        const vec t{i < 128 ? (i & 1 ? ~limb(0) : 0) : R(), t1 ? t1 : 1};
        const vec sq = square(t);
        for (int dd = -2; dd <= 3; ++dd) {
            vec a(sq), d(sq.size() + 1, 0);
            a.push_back(0);
            if (dd == 3) d[2] = oracle::add_n(d.data(), t.data(), t.data(), 2, 0);
            else d[0] = limb(dd < 0 ? -dd : dd);
            if (dd < 0) oracle::sub_n(a.data(), a.data(), d.data(), a.size(), 0);
            else oracle::add_n(a.data(), a.data(), d.data(), a.size(), 0);
            while (!a.empty() && !a.back()) a.pop_back();
            if (a.size() < 3) continue;   // t = B: t^2 - 1, t^2 - 2
            vec s, r, s2, r2;
            CHECK(planned(a, root_want::remainder, sqrt_method::word, s, r));
            CHECK_MSG(valid(a.data(), a.size(), s.data(), 2, r.data()), "word: two-limb root, i %d dd %d", i, dd);
            CHECK(planned(a, root_want::remainder, sqrt_method::single, s2, r2) && s2 == s && r2 == r);
        }
    }
    // the two-limb root's q = B: t = x B (x normalized or not), a = t^2 - 1 has r1 = 2 s1 in its top half; t^2 - 2 and
    // t^2 + 2 t beside it
    for (size_t M = 2; M <= 2; ++M)
        for (int i = 0; i < 400; ++i) {
            vec t(M, 0);
            t[M - 1] = i < 64 ? limb(1) << i : i < 128 ? ~limb(0) >> (i - 64) : R() | (i & 1 ? limb(1) << 63 : 0);
            if (!t[M - 1]) t[M - 1] = 1;
            if (i % 3 == 2) t[R.below(unsigned(M))] |= R();
            const vec sq = square(t);
            for (int dd : {-1, -2, 3}) {
                vec a(sq), d(sq.size() + 1, 0);
                a.push_back(0);
                if (dd == 3) d[M] = oracle::add_n(d.data(), t.data(), t.data(), M, 0);
                else d[0] = limb(-dd);
                if (dd < 0) oracle::sub_n(a.data(), a.data(), d.data(), a.size(), 0);
                else oracle::add_n(a.data(), a.data(), d.data(), a.size(), 0);
                while (!a.empty() && !a.back()) a.pop_back();
                if (a.size() < 3) continue;
                vec s, r, s2, r2;
                CHECK(planned(a, root_want::remainder, sqrt_method::word, s, r));
                CHECK_MSG(valid(a.data(), a.size(), s.data(), s.size(), r.data()), "word q = B: M %zu i %d dd %d", M, i, dd);
                CHECK(planned(a, root_want::remainder, sqrt_method::single, s2, r2) && s2 == s && r2 == r);
            }
        }
    // small lengths: every method and residue, every pattern
    for (size_t na = 1; na <= 40; ++na)
        for (unsigned pattern = 0; pattern < 8; ++pattern) shape(na, pattern, true);
    for (size_t na : {size_t(63), size_t(64), size_t(101), size_t(200), size_t(399), size_t(400), size_t(401), size_t(402)})
        for (unsigned pattern = 0; pattern < 8; ++pattern) shape(na, pattern, true);
    // the ring's bound (m + 1 = sqrt_ring_min) and the products' tiers: every method on two patterns
    for (size_t na : {2 * sqrt_ring_min - 5, 2 * sqrt_ring_min - 4, 2 * sqrt_ring_min - 3, 2 * sqrt_ring_min - 2, size_t(1501),
                      size_t(5000), size_t(20001)})
        for (unsigned pattern = 0; pattern < 2; ++pattern)
            if (!slow || na < 2000) shape(na, pattern * 3, true);
    // large: the dispatch's choice, and the forced ring beyond the PQ16 shapes (an NTT48 ring)
    if (!slow) {
        for (size_t na : {size_t(60001), size_t(150000)}) shape(na, 0, false, 1, true);
        vec a(230001), s, r;
        fill(a.data(), a.size(), 0);
        CHECK(planned(a, root_want::remainder, sqrt_method::single, s, r, 1, 1));
        CHECK_MSG(valid(a.data(), a.size(), s.data(), s.size(), r.data()), "sqrtrem na %zu on an NTT48 ring", a.size());
        vec t(115000);
        fill(t.data(), t.size(), 0);
        const vec b = near_square(t, 1, 1);
        CHECK(planned(b, root_want::remainder, sqrt_method::single, s, r, 1, 1));
        CHECK_MSG(valid(b.data(), b.size(), s.data(), s.size(), r.data()), "sqrtrem near a square na %zu on an NTT48 ring",
                  b.size());
    }
    // the dispatch over random lengths (log-uniform)
    for (int i = 0; i < (slow ? 20 : 80); ++i) shape((size_t(1) << R.below(14)) + R.below(64), unsigned(R.below(8)), false);
    // a team: the forced plans at its width
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        const unsigned w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
        if (w && !slow) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            sbn4::team_options to;
            to.cpus = cpus.data();
            to.width = w;
            std::vector<uint8_t> store(sbn4::team_storage_bytes(to));
            CHECK(sbn4::team_prepare(&team_t, to, store.data(), store.size()).ok());
            for (size_t na : {size_t(3001), size_t(9000), size_t(24001)}) shape(na, 0, true, w, true);
            sbn4::team_destroy(team_t);
        }
    }
    std::printf("sqrt_gate: %u cases (%u near a square); plans word %u, single %u (%u on a PQ16 ring, %u on an NTT48 ring); "
                "%u exact; %u mutations caught; %.2f s\n",
                cases, nears, ran[0], ran[1], rings, ntts, exacts, mutations, gate::seconds() - t0);
    CHECK(ran[0] && ran[1] && rings && (slow || ntts) && exacts && mutations == cases);
    return gate::finish("sqrt_gate");
}
