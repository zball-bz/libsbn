// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer division (api/div.hpp, plan/div.hpp; docs/design/div.md): q b + r = a and 0 <= r < b decided exactly (the
// reference product up to 250000-limb rectangles, above by residues modulo two fresh 61-bit primes, and r < b limb by
// limb); every method forced (word, school, single, blocks at several block lengths; halves at several splits and
// hensel on exact multiples) on both sides of the dispatch's bounds and the residue's ring bound, the dispatch's choice too; divisors by
// pattern (random, all ones, powers of B and 2^63 B^k, a top limb 1 or small: even divisors and trailing zero limbs for
// the halves); dividends random, near a multiple of b on both sides (the guard limb cannot decide: the residue settles),
// exact multiples, the largest quotient and remainder; div and divexact against divrem's q; each plan executed in a
// frame of exactly its quote ending at a PROT_NONE page, nothing allocated, the frame rewound; a limit one byte below the
// quote: insufficient needing exactly it; the one-call API with top zero limbs in a and a below b; plans on a team of 4
// (2 with fewer CPUs); the checker caught a perturbed quotient and remainder on every case (mutation). Hensel division
// (plan/bdiv.hpp): b x = 1 and q b = a (mod B^m) against the reference product, Newton forced from one limb, in frames
// of exactly the quote.
#include "api/div.hpp"
#include "api/mul.hpp"
#include "core/bdiv.hpp"
#include "plan/bdiv.hpp"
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
using sbn4::plan::div_method;
using sbn4::plan::residue_want;
using vec = std::vector<limb>;
gate::rng R(0xd17d1f);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 29;
uint64_t prime_state = 0x5eed;
unsigned ran[6], rings, team_rings, ntts, splits, yspecs, exacts, hensels, mutations, cases;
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

vec product(const limb *a, size_t an, const limb *b, size_t bn) {
    vec p(an + bn);
    if (an * bn <= 250000) oracle::mul(p.data(), a, an, b, bn);
    else CHECK(sbn4::mul(reg.exec(), p.data(), a, an, b, bn).ok());
    return p;
}

bool below(const limb *r, const limb *b, size_t nb) {
    for (size_t i = nb; i-- > 0;)
        if (r[i] != b[i]) return r[i] < b[i];
    return false;
}

// Hensel division in frames of exactly the quote: b x = 1 and q b = a (mod B^m) by the reference product.
void hensel(size_t m, size_t bn, size_t school_max, unsigned pattern) {
    using namespace sbn4::plan;
    vec a(m), b(bn), x(m), q(m);
    fill(a.data(), m, pattern / 2);
    fill(b.data(), bn, pattern);
    b[0] |= 1;
    const mul_rule rule{&default_tuning(), 1, false};
    auto low = [&](const vec &u) {
        const size_t vn = std::min(bn, m);
        vec P(m + vn);
        oracle::mul(P.data(), u.data(), m, b.data(), vn);
        P.resize(m);
        return P;
    };
    {
        const uint64_t need = binvert_bytes(m, bn, rule, school_max);
        CHECK(need <= guard_room);
        sbn4::frame f(guard + guard_room - need, need);
        allocation_watch_start();
        binvert(sbn4::exec{f}, x.data(), b.data(), bn, m, rule, school_max);
        CHECK(allocation_watch_stop() == 0 && f.used() == 0);
        vec one(m, 0);
        one[0] = 1;
        CHECK_MSG(low(x) == one, "binvert m %zu bn %zu school_max %zu", m, bn, school_max);
    }
    {
        const uint64_t need = bdiv_q_bytes(m, bn, rule, school_max);
        CHECK(need <= guard_room);
        sbn4::frame f(guard + guard_room - need, need);
        allocation_watch_start();
        bdiv_q(sbn4::exec{f}, q.data(), a.data(), b.data(), bn, m, rule, school_max);
        CHECK(allocation_watch_stop() == 0 && f.used() == 0);
        CHECK_MSG(low(q) == a, "bdiv_q h %zu bn %zu school_max %zu", m, bn, school_max);
    }
    if (bn <= sbn4::core::bdiv_u52_bn) {   // the IFMA schoolbook, in place
        vec u(a);
        sbn4::core::bdiv_q_u52(u.data(), m, b.data(), bn);
        CHECK_MSG(low(u) == a, "bdiv_q_u52 h %zu bn %zu", m, bn);
    }
    ++hensels;
}

// q b + r = a (q of qn limbs, r of nb, a of na).
bool reconstructs(const limb *a, size_t na, const limb *b, size_t nb, const limb *q, size_t qn, const limb *r) {
    if (qn * nb <= 250000) {
        vec P(qn + nb + 1, 0);
        oracle::mul(P.data(), q, qn, b, nb);
        limb c = oracle::add_n(P.data(), P.data(), r, nb, 0);
        for (size_t i = nb; c && i < P.size(); ++i) c = (++P[i] == 0);
        for (size_t i = 0; i < P.size(); ++i)
            if (P[i] != (i < na ? a[i] : 0)) return false;
        return true;
    }
    for (int k = 0; k < 2; ++k) {
        const uint64_t p = oracle::random_prime61(prime_state);
        const unsigned __int128 l = (unsigned __int128)oracle::mod_words(q, qn, p) * oracle::mod_words(b, nb, p) +
                                    oracle::mod_words(r, nb, p);
        if (uint64_t(l % p) != oracle::mod_words(a, na, p)) return false;
    }
    return true;
}
bool valid(const limb *a, size_t na, const limb *b, size_t nb, const limb *q, size_t qn, const limb *r) {
    return below(r, b, nb) && reconstructs(a, na, b, nb, q, qn, r);
}

// The checker must reject q + 1 with r and q with r + 1 (r - 1 when r is b - 1 cannot be told from... both perturbed).
void mutation(const limb *a, size_t na, const limb *b, size_t nb, const limb *q, size_t qn, const limb *r) {
    vec q1(q, q + qn), r1(r, r + nb);
    for (size_t i = 0; i < qn && ++q1[i] == 0; ++i) {}
    CHECK_MSG(!valid(a, na, b, nb, q1.data(), qn, r), "mutation: q + 1 passed (na %zu nb %zu)", na, nb);
    for (size_t i = 0; i < nb && ++r1[i] == 0; ++i) {}
    CHECK_MSG(!valid(a, na, b, nb, q, qn, r1.data()), "mutation: r + 1 passed (na %zu nb %zu)", na, nb);
    ++mutations;
}

// One forced plan in a frame of exactly its quote; the quote's limit checks; the result against a.
bool planned(const vec &a, const vec &b, residue_want want, div_method m, size_t s, vec &q, vec &r,
             unsigned width = 1, int residue = -1) {
    using namespace sbn4::plan;
    const size_t na = a.size(), nb = b.size(), qn = na - nb + 1;
    div_plan p, p2;
    const sbn4::status st = div_query_method(na, nb, want, m, s, {0, width}, p, sbn4::plan::default_tuning(), residue);
    if (!st.ok()) {
        CHECK_MSG(st.c == sbn4::code::unsupported, "query na %zu nb %zu method %d: code %d", na, nb, int(m), int(st.c));
        return false;
    }
    CHECK(p.frame_bytes <= guard_room && p.method == uint8_t(m));
    gate::guarded<limb> gq(qn), gr(nb);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    div_execute(p, width > 1 ? sbn4::exec{f, sbn4::team_view{team_t, 0, width}} : sbn4::exec{f}, gq.data(),
                want == residue_want::remainder ? gr.data() : nullptr, a.data(), b.data());
    CHECK(allocation_watch_stop() == 0 && gq.intact() && gr.intact() && f.used() == 0);
    q.assign(gq.data(), gq.data() + qn);
    r.assign(gr.data(), gr.data() + nb);
    if (p.frame_bytes) {
        const sbn4::status s2 = div_query_method(na, nb, want, m, s, {p.frame_bytes, width}, p2,
                                                sbn4::plan::default_tuning(), residue);
        CHECK_MSG(s2.ok() && !std::memcmp(&p, &p2, sizeof p), "at the quote: na %zu nb %zu method %d", na, nb, int(m));
        const sbn4::status s3 = div_query_method(na, nb, want, m, s, {p.frame_bytes - 1, width}, p2,
                                                sbn4::plan::default_tuning(), residue);
        CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "below the quote: na %zu nb %zu method %d",
                  na, nb, int(m));
    }
    const sbn4::plan::div_info d = div_describe(p);
    rings += d.residue == sbn4::plan::residue_kind::ring;
    team_rings += d.residue == sbn4::plan::residue_kind::ring && p.res.sp.width > 1;
    splits += p.res.low > 0;
    ntts += d.residue == sbn4::plan::residue_kind::ntt48_ring;
    yspecs += d.yspec;
    ++ran[unsigned(m)];
    return true;
}

// a = k b + d (d: 0, small, or b - small, i.e. near the next multiple), k of kn limbs.
vec near_multiple(const vec &b, size_t kn, unsigned kind, size_t t) {
    vec k(kn);
    fill(k.data(), kn, R.below(8));
    vec a = product(k.data(), kn, b.data(), b.size());
    vec d(b.size() + 1, 0);
    if (kind == 1) {   // + d, d < B^t
        for (size_t i = 0; i < t && i < b.size(); ++i) d[i] = R();
        if (t) d[t - 1] >>= R.below(64);
    } else if (kind == 2) {   // + b - d: a = (k + 1) b - d
        vec x(b.size() + 1, 0);
        for (size_t i = 0; i < t && i < b.size(); ++i) x[i] = R();
        if (t) x[t - 1] >>= R.below(64);
        if (std::all_of(x.begin(), x.end(), [](limb v) { return !v; })) x[0] = 1;
        vec bb(b);
        bb.push_back(0);
        oracle::sub_n(d.data(), bb.data(), x.data(), d.size(), 0);
    }
    a.resize(std::max(a.size(), d.size()) + 1, 0);
    limb c = oracle::add_n(a.data(), a.data(), d.data(), d.size(), 0);
    for (size_t i = d.size(); c && i < a.size(); ++i) c = (++a[i] == 0);
    while (a.size() > b.size() && !a.back()) a.pop_back();
    return a;
}

// Every method (and the dispatch) on one a, b; div and divexact against divrem's q.
void one(const vec &a, const vec &b, bool exact, bool all, unsigned width = 1) {
    using namespace sbn4::plan;
    const size_t na = a.size(), nb = b.size(), qn = na - nb + 1;
    if (na < nb || !a.back()) return;
    ++cases;
    vec q0, r0, q, r;
    bool have = false;
    const div_method mine = div_method_for(na, nb, residue_want::remainder);
    for (div_method m : {div_method::word, div_method::school, div_method::single, div_method::blocks}) {
        if (!all && m != mine) continue;
        if (all && m != mine && m == div_method::school && qn * nb > (size_t(1) << 22)) continue;
        const size_t ss[] = {0, std::max<size_t>(1, nb / 2), nb, nb + nb / 3};
        for (size_t s : ss)
        for (int res : {-1, 1, 2}) {   // 2: a split NTT48 ring (plan/residue.hpp residue_split)
            if (s && (m != div_method::blocks || (qn + s - 1) / s < 2 || (!all && s != 0))) continue;
            if (res >= 2 && (gate::asan || gate::tsan) && width == 1) continue;   // sanitizers: split rings on the team alone
            if (res >= 0 && (!all || (m != div_method::single && m != div_method::blocks))) continue;
            if (!planned(a, b, residue_want::remainder, m, s, q, r, width, res)) continue;
            char what[112];
            std::snprintf(what, sizeof what, "divrem %s s %zu residue %d na %zu nb %zu", div_method_name(m), s, res, na, nb);
            const bool ok = valid(a.data(), na, b.data(), nb, q.data(), qn, r.data());
            CHECK_MSG(ok, "%s", what);
            if (!have && ok) {
                q0 = q, r0 = r, have = true;
                mutation(a.data(), na, b.data(), nb, q.data(), qn, r.data());
            }
            if (have) CHECK_MSG(q == q0 && r == r0, "%s: differs", what);
            if (planned(a, b, residue_want::quotient, m, s, q, r, width, res)) CHECK_MSG(q == q0, "div %s", what);
            if (exact && planned(a, b, residue_want::exact, m, s, q, r, width, res)) {
                CHECK_MSG(q == q0, "divexact %s", what);
                ++exacts;
            }
        }
    }
    if (!have) return;
    if (exact)   // the halves at several splits (0: the dispatch's)
        for (size_t h : all ? std::vector<size_t>{0, 1, qn / 3, qn / 2, qn - 1, qn} : std::vector<size_t>{0})
            if (planned(a, b, residue_want::exact, div_method::halves, h, q, r, width))
                CHECK_MSG(q == q0, "divexact halves h %zu na %zu nb %zu", h, na, nb);
    if (exact && planned(a, b, residue_want::exact, div_method::hensel, 0, q, r, width))
        CHECK_MSG(q == q0, "divexact hensel na %zu nb %zu", na, nb);
    if (width > 1) return;
    // the one-call API, with top zero limbs in a
    vec az(a);
    az.push_back(0);
    vec qz(qn + 1, 0x5a5a), rz(nb, 0x5a5a);
    const size_t used = reg.stack().used();
    allocation_watch_start();
    const sbn4::status st = sbn4::divrem(reg.exec(), qz.data(), rz.data(), az.data(), az.size(), b.data(), nb);
    CHECK(allocation_watch_stop() == 0 && reg.stack().used() == used);
    CHECK_MSG(st.ok() && qz.back() == 0 && vec(qz.begin(), qz.end() - 1) == q0 && rz == r0, "fresh divrem na %zu nb %zu", na,
              nb);
    vec qq(qn);
    CHECK(sbn4::div(reg.exec(), qq.data(), a.data(), na, b.data(), nb).ok() && qq == q0);
    if (exact) CHECK(sbn4::divexact(reg.exec(), qq.data(), a.data(), na, b.data(), nb).ok() && qq == q0);
}

void shape(size_t na, size_t nb, unsigned pattern, bool all, unsigned width = 1, bool light = false) {
    vec b(nb);
    fill(b.data(), nb, pattern);
    if (na < nb) return;
    const size_t qn = na - nb + 1;
    vec a(na);
    fill(a.data(), na, pattern / 2 + 3 * (pattern & 1));
    one(a, b, false, all, width);
    if (light) {
        one(near_multiple(b, std::max<size_t>(1, qn - 1), 2, 1), b, false, all, width);
        return;
    }
    // near a multiple: below and above, within one limb and within about half the divisor; an exact multiple
    const size_t kn = std::max<size_t>(1, qn - 1);
    const size_t t = nb >= 4 ? std::max<size_t>(1, nb / 2) : 1;
    one(near_multiple(b, kn, 1 + (pattern & 1), t), b, false, all, width);
    one(near_multiple(b, kn, 1, 1), b, false, all, width);
    one(near_multiple(b, kn, 0, 0), b, true, all, width);
    if (pattern == 0) {   // the largest quotient and remainder: a = b (B^qn - 1) + b - 1 = b B^qn - 1
        vec bq(qn + nb, 0);
        std::memcpy(bq.data() + qn, b.data(), nb * 8);
        for (size_t i = 0; i < bq.size(); ++i)
            if (bq[i]--) break;
        while (!bq.back()) bq.pop_back();
        one(bq, b, false, all, width);
    }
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
    using sbn4::plan::div_ring_min;
    // Hensel division: the schoolbook, Newton from one limb and from the default base, short and long divisors
    for (size_t school_max : {size_t(1), size_t(3), sbn4::plan::bdiv_school_max})
        for (size_t m : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(17), size_t(48), size_t(49), size_t(97), size_t(300)})
            for (size_t bn : {size_t(1), size_t(2), m / 2 + 1, m, m + 3})
                hensel(m, bn, school_max, unsigned(m + bn) % 8);
    for (size_t m : {size_t(1000), size_t(3001), size_t(12000)})
        for (size_t bn : {size_t(7), m / 3, m})
            if (!slow || m < 5000) hensel(m, bn, sbn4::plan::bdiv_school_max, unsigned(bn) % 8);
    // the IFMA schoolbook at every vector count (divisors to 32 limbs: 1..6 vectors), every pattern
    for (size_t bn : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(6), size_t(7), size_t(8), size_t(9),
                      size_t(12), size_t(13), size_t(15), size_t(16), size_t(19), size_t(20), size_t(25), size_t(26),
                      size_t(31), size_t(32)})
        for (size_t m : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(7), size_t(13), size_t(14), size_t(33),
                         size_t(100), size_t(257), size_t(2000)})
            for (unsigned pattern = 0; pattern < (m <= 100 ? 8u : 2u); ++pattern) {
                vec a(m), b(bn), u, w(m);
                fill(a.data(), m, pattern / 2 + 1);
                fill(b.data(), bn, pattern);
                b[0] |= 1;
                u = a;
                vec r(a);
                sbn4::core::bdiv_q_school(w.data(), r.data(), b.data(), bn, m, sbn4::core::binvert_limb(b[0]));
                sbn4::core::bdiv_q_u52(u.data(), m, b.data(), bn);
                CHECK_MSG(u == w, "bdiv_q_u52 against the schoolbook: h %zu bn %zu pattern %u", m, bn, pattern);
                ++hensels;
            }
    // the interleaved chains (two or three dividends of one divisor, lengths around and below the divisor's) against
    // one at a time
    for (size_t bn : {size_t(1), size_t(2), size_t(4), size_t(5), size_t(7), size_t(13), size_t(20), size_t(32)})
        for (size_t m : {size_t(1), size_t(3), size_t(13), size_t(14), size_t(40), size_t(301)})
            for (unsigned k = 2; k <= 3; ++k) {
                const size_t hs[3] = {m, m > 6 ? m - 5 : m + 3, 2 * m + 1};
                vec b(bn), in[3], one[3];
                fill(b.data(), bn, unsigned(m + bn) % 8);
                b[0] |= 1;
                sbn4::core::limb *qs[3];
                for (unsigned j = 0; j < k; ++j) {
                    in[j].resize(hs[j]);
                    fill(in[j].data(), hs[j], j + 1);
                    one[j] = in[j];
                    sbn4::core::bdiv_q_u52(one[j].data(), hs[j], b.data(), bn);
                    qs[j] = in[j].data();
                }
                sbn4::core::bdiv_q_u52_many(qs, hs, k, b.data(), bn);
                for (unsigned j = 0; j < k; ++j)
                    CHECK_MSG(in[j] == one[j], "bdiv_q_u52_many: k %u chain %u h %zu bn %zu", k, j, hs[j], bn);
                ++hensels;
            }
    // small shapes: every method, every pattern
    for (size_t nb : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(6), size_t(7), size_t(17), size_t(31), size_t(33), size_t(64),
                      size_t(192), size_t(193)})
        for (size_t qn : {size_t(1), size_t(2), size_t(3), size_t(9), size_t(64), size_t(255), size_t(257), size_t(700)})
            for (unsigned pattern = 0; pattern < 8; ++pattern)
                if (qn <= 257 || pattern < 2) shape(nb + qn - 1, nb, pattern, true);
    // the ring's bound and the products' tiers: every method on two patterns
    for (size_t nb : {div_ring_min - 1, div_ring_min, size_t(1500), size_t(5000)})
        for (size_t qn : {size_t(1), size_t(7), nb / 3, nb - 1, nb + 1, 2 * nb + 5, 5 * nb / 2})
            for (unsigned pattern = 0; pattern < 2; ++pattern)
                if (!slow || nb < 2000) shape(nb + qn - 1, nb, pattern * 3, true);
    // large: the dispatch's method (the residue on a PQ16 ring; blocks), one pattern
    if (!slow)
        for (auto [qn, nb] : {std::pair<size_t, size_t>{40000, 30000}, {30000, 3000}, {200000, 20}, {150000, 2}, {100, 100000},
                              {12000, 160000}, {60000, 105000}})
            shape(nb + qn - 1, nb, 0, false, 1, true);
    // the dispatch over random shapes (log-uniform)
    for (int i = 0; i < (slow ? 20 : 60); ++i) {
        const size_t nb = (size_t(1) << R.below(13)) + R.below(64), qn = (size_t(1) << R.below(13)) + R.below(64);
        shape(nb + qn - 1, nb, unsigned(R.below(8)), false);
    }
    // a team: the forced plans of blocks and single at its width
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        const unsigned w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
        if (w) {   // the sanitizers: the first shape alone
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            sbn4::team_options to;
            to.cpus = cpus.data();
            to.width = w;
            std::vector<uint8_t> store(sbn4::team_storage_bytes(to));
            CHECK(sbn4::team_prepare(&team_t, to, store.data(), store.size()).ok());
            for (auto [qn, nb] : {std::pair<size_t, size_t>{3000, 4000}, {9000, 2500}, {700, 1200}}) {
                shape(nb + qn - 1, nb, 0, true, w);
                if (slow) break;
            }
            CHECK(team_rings > 0);   // the residue's ring on a shape the team splits (spectrum_query's width)
            // the composite's NTT48 products on the team (plan/mul.cpp team_ntt48): blocks whose residue and estimates
            // route NTT48 (bench/runs/2026-10-30_divmt)
            for (auto [qn, nb] : {std::pair<size_t, size_t>{120000, 170000}})
                if (!slow) shape(nb + qn - 1, nb, 0, true, w);
            sbn4::team_destroy(team_t);
        }
    }
    // shared-inverse exact division pair (plan::div_pair_query / divexact_pair_execute): same divisor b,
    // different dividend lengths na0 != na1, including Fable 5.2 audit counterexamples and random length pairs
    {
        using namespace sbn4::plan;
        auto check_pair = [&](size_t q0n, size_t q1n, size_t nb) {
            vec b(nb), q0(q0n), q1(q1n);
            fill(b.data(), nb, 0);
            fill(q0.data(), q0n, 1);
            fill(q1.data(), q1n, 2);
            vec a0(q0n + nb), a1(q1n + nb);
            CHECK(sbn4::mul(reg.exec(), a0.data(), q0.data(), q0n, b.data(), nb).ok());
            CHECK(sbn4::mul(reg.exec(), a1.data(), q1.data(), q1n, b.data(), nb).ok());
            while (a0.size() > 1 && !a0.back()) a0.pop_back();
            while (a1.size() > 1 && !a1.back()) a1.pop_back();
            div_pair_plan p{};
            CHECK(div_pair_query(a0.size(), a1.size(), nb, {}, p).ok());
            std::vector<uint8_t> room(static_cast<size_t>(p.frame_bytes));
            sbn4::frame fr(room.data(), room.size());
            vec out0(a0.size() - nb + 1), out1(a1.size() - nb + 1);
            allocation_watch_start();
            divexact_pair_execute(p, sbn4::exec{fr}, out0.data(), a0.data(), a0.size(), out1.data(), a1.data(), a1.size(), b.data());
            CHECK(allocation_watch_stop() == 0 && fr.peak() <= p.frame_bytes);
            while (out0.size() > q0n && !out0.back()) out0.pop_back();
            while (out1.size() > q1n && !out1.back()) out1.pop_back();
            CHECK(out0 == q0 && out1 == q1);
        };
        for (auto [q0n, q1n, nb] : {std::tuple<size_t, size_t, size_t>{71, 61, 13},
                                    {101, 51, 20},
                                    {200, 120, 40},
                                    {800, 1500, 300},
                                    {4899, 1853, 1100},
                                    {3500, 5000, 1200},
                                    {1200, 1200, 1200}}) {
            if (slow && std::max(q0n, q1n) > 1500) continue;
            check_pair(q0n, q1n, nb);
        }
        for (int i = 0; i < (slow ? 10 : 30); ++i) {
            const size_t nb = 3 + R.below(slow ? 300 : 1200);
            const size_t q0n = 1 + R.below(slow ? 1200 : 4000);
            const size_t q1n = 1 + R.below(slow ? 1200 : 4000);
            check_pair(q0n, q1n, nb);
        }
    }
    // the long divisors' blocks (plan/div.hpp div_block_long), the queries alone: one block to nb quotient limbs (11 nb / 10
    // for the quotient), then blocks of 3 nb / 5 to 2 nb, 3 nb / 4 beyond
    {
        using namespace sbn4::plan;
        const size_t nb = 170000;
        const auto t_of = [&](size_t qn, residue_want want) {
            div_plan p;
            CHECK(div_query(nb + qn - 1, nb, want, {}, p).ok());
            return p.method == uint8_t(div_method::single) ? uint64_t(1) : p.method == uint8_t(div_method::blocks) ? p.t : 0;
        };
        CHECK(t_of(nb, residue_want::remainder) == 1 && t_of(nb + 1, residue_want::remainder) == 2);
        CHECK(t_of(nb * 11 / 10, residue_want::quotient) == 1 && t_of(nb * 11 / 10 + 1, residue_want::quotient) == 2);
        CHECK(t_of(2 * nb, residue_want::remainder) == 3 && t_of(3 * nb, residue_want::remainder) == 4);
        CHECK(t_of(nb - 1, residue_want::remainder) == 1 && div_method_for(2 * 131071, 131071, residue_want::remainder) ==
                                                              div_method::blocks);   // below div_block_long: nb / 2
    }
    std::printf("div_gate: %u cases; plans word %u, school %u, single %u, blocks %u (%u on a PQ16 ring, %u on an NTT48 ring, %u "
                "split, %u on Y's spectrum), halves %u, hensel %u; %u exact; %u Hensel divisions; %u mutations caught; %.2f s\n",
                cases, ran[0], ran[1], ran[2], ran[3], rings, ntts, splits, yspecs, ran[4],
                ran[5], exacts, hensels, mutations, gate::seconds() - t0);
    CHECK(ran[0] && ran[1] && ran[2] && ran[3] && ran[4] && ran[5] && rings && (slow || ntts) && (slow || splits) &&
          yspecs && exacts && hensels && mutations == cases);
    return gate::finish("div_gate");
}
