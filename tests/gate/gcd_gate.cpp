// SPDX-License-Identifier: LGPL-3.0-or-later
// The GCD on the products (plan/gcd.hpp, docs/design/gcd.md step 3):
// - the HGCD forced at small switches (leaf 4..16, finish 8..40; the matrix products by dots from 16 limbs; the
//   approximate HGCD from nodes of 12 limbs) against tests/support/oracle's binary GCD from 9 to
//   800 limbs: random, common factors, a common power of two, equal, near-equal, Fibonacci neighbours, unbalanced, a
//   long first quotient, a long quotient inside a balanced pair (b = Q u + v, a = b + u), powers of two;
// - the default plan from 1025 limbs on known GCDs: g x and g y (the result r: g | r, r | a, r | b, r / g one limb
//   dividing x and y), Fibonacci neighbours times g (gcd exactly g), long quotients; the default plan and the forced
//   small switches agree;
// - every call in a frame of exactly its quote ending at a PROT_NONE page; the quote is exact (a byte less:
//   insufficient, needed = the quote); inputs preserved; only g's limbs written;
// - the one call (sbn4::gcd): zeros, top zeros, one- and two-limb operands at any length, the small path;
// - on a team of 2..4 ranks the results of one rank (5000, 24000 and 50000 limbs: from 50000 the applications' sums
//   on the team's ranks; the sanitizers the first);
// - beyond the sanitizers, the NTT48 levels: g x and g y at 140000 limbs, and at 262144 a pair whose top has a matrix
//   of little reduction (the application by pieces; gcd exactly g), one rank and the team.
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using limb = uint64_t;
using vec = std::vector<limb>;

static gate::rng R(0x6cd0a11bull);
static uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
static constexpr size_t guard_room = size_t(1) << 30;
static constexpr limb canary = 0x5a5a5a5a5a5a5a5aull;
static std::vector<uint8_t> scratch(size_t(256) << 20);

static size_t norm(const vec &a) {
    size_t n = a.size();
    while (n && !a[n - 1]) --n;
    return n;
}
static vec trimmed(vec a) {
    a.resize(norm(a));
    return a;
}
static vec random_vec(size_t n) {
    vec x(n);
    for (auto &v : x) v = R();
    if (n) x[n - 1] |= limb(1) << 63;
    return x;
}
static vec mulv(const vec &a, const vec &b) {
    vec r(a.size() + b.size());
    frame f(scratch.data(), scratch.size());
    if (!a.empty() && !b.empty()) {
        const sbn4::plan::mul_rule rule{&default_tuning(), 1, false};
        sbn4::plan::mul_by_rule(exec{f}, r.data(), a.data(), a.size(), b.data(), b.size(), false, rule);
    }
    return trimmed(r);
}
static vec addv(const vec &a, const vec &b) {
    const vec &l = a.size() >= b.size() ? a : b, &s = a.size() >= b.size() ? b : a;
    vec r(l.size() + 1, 0);
    vec t(l.size(), 0);
    std::copy(s.begin(), s.end(), t.begin());
    r[l.size()] = oracle::add_n(r.data(), l.data(), t.data(), l.size(), 0);
    return trimmed(r);
}
// a mod b (b nonzero, normalized), and whether b | a.
static vec modv(const vec &a, const vec &b) {
    if (norm(a) < b.size()) return trimmed(a);
    vec q(a.size() - b.size() + 1), r(b.size());
    frame f(scratch.data(), scratch.size());
    CHECK(sbn4::divrem(exec{f}, q.data(), r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    return trimmed(r);
}

// g = gcd(a, b) by the plan p in a frame of exactly its quote (on the first ranks of a team when given); checks the
// frame, inputs, untouched limbs of g.
static vec run(const gcd_plan &p, const vec &a, const vec &b, team_view tv = {}) {
    vec g(std::min(a.size(), b.size()) + 4, canary);
    const vec a0 = a, b0 = b;
    CHECK(p.frame_bytes <= guard_room);
    frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const size_t gn = gate::watched([&] { return gcd_execute(p, exec{f, tv}, g.data(), a.data(), b.data()); }, "gcd_execute");
    CHECK(f.used() == 0 && f.peak() <= p.frame_bytes);
    CHECK(a == a0 && b == b0);
    CHECK(std::all_of(g.begin() + long(gn), g.end(), [](limb x) { return x == canary; }));
    g.resize(gn);
    return g;
}

static gcd_plan plan_forced(size_t na, size_t nb, size_t leaf, size_t finish, size_t dot = gcd_dot_min,
                            size_t reduce = gcd_reduce_min) {
    gcd_plan p{};
    const status st = gcd_query_forced(na, nb, gcd_method::hgcd, leaf, finish, mul_limits{}, p, default_tuning(), dot,
                                       reduce);
    CHECK(st.ok());
    return p;
}
static gcd_plan plan_default(size_t na, size_t nb) {
    gcd_plan p{};
    CHECK(gcd_query(na, nb, mul_limits{}, p).ok());
    // The quote is exact: a byte less is insufficient with the quote as needed.
    if (p.frame_bytes) {
        gcd_plan q{};
        const status s = gcd_query(na, nb, mul_limits{p.frame_bytes - 1, 1}, q);
        CHECK(s.c == code::insufficient && s.needed == p.frame_bytes);
        CHECK(gcd_query(na, nb, mul_limits{p.frame_bytes, 1}, q).ok());
    }
    return p;
}

static vec reference(const vec &a, const vec &b) {
    vec g(std::max(a.size(), b.size()) + 1);
    g.resize(oracle::gcd(g.data(), a.data(), a.size(), b.data(), b.size()));
    return g;
}

// Fibonacci neighbours of n limbs (by additions; n small).
static void fibonacci(size_t n, vec &f1, vec &f0) {
    f0 = vec{0};
    f1 = vec{1};
    while (norm(f1) < n) {
        vec t = addv(f1, f0);
        f0 = f1;
        f1 = t;
    }
}

// Pairs of about n and m limbs by kind.
static void make(unsigned kind, size_t n, size_t m, vec &a, vec &b) {
    a = random_vec(n);
    b = random_vec(m);
    switch (kind) {
    case 1: {   // common factor
        const size_t k = 1 + R.below(std::min(n, m));
        const vec g = random_vec(k);
        a = mulv(random_vec(n > k ? n - k : 1), g);
        b = mulv(random_vec(m > k ? m - k : 1), g);
        break;
    }
    case 2: {   // a common power of two: shift both left by z bits, z < 64 min
        const size_t z = 1 + R.below(64 * std::min(n, m) / 2);
        for (vec *v : {&a, &b}) {
            vec s(v->size() + z / 64 + 1, 0);
            for (size_t i = 0; i < v->size(); ++i) {
                s[i + z / 64] |= (*v)[i] << (z % 64);
                if (z % 64) s[i + z / 64 + 1] |= (*v)[i] >> (64 - z % 64);
            }
            *v = trimmed(s);
        }
        break;
    }
    case 3:
        b = a;
        break;
    case 4: {   // near-equal
        b = a;
        limb c = 1 + R.below(1u << 20);
        for (size_t i = 0; i < b.size() && c; ++i) {
            b[i] += c;
            c = b[i] < c;
        }
        b = trimmed(b);
        break;
    }
    case 5: {   // unbalanced through a long first quotient: a = q b + r, q of about n / 3 limbs
        const vec q = random_vec(std::max<size_t>(n / 3, 2)), r = random_vec(std::max<size_t>(m / 2, 1));
        a = addv(mulv(q, b), r);
        break;
    }
    case 7: {   // a long quotient inside a balanced pair: b = Q u + v, a = b + u (quotients 1, then Q of n / 3 limbs)
        const size_t k = std::max<size_t>(n / 3, 2), mu = n > k + 1 ? n - k : 2;
        const vec u = random_vec(mu), v = random_vec(mu - 1), Q = random_vec(k);
        b = addv(mulv(Q, u), v);
        a = addv(b, u);
        break;
    }
    case 6:   // powers of two
        a = vec(n, 0);
        b = vec(m, 0);
        a[n - 1] = limb(1) << R.below(64);
        b[R.below(m)] = limb(1) << R.below(64);
        b = trimmed(b);
        break;
    }
}

static void forced_checks() {
    static constexpr size_t sizes[] = {9, 17, 33, 64, 100, 200, 400, 800};
    // {leaf, finish, dots from, approximate HGCD from}: the last two run the matrix products by dots from 16 limbs,
    // the last the approximate HGCD from nodes of 12 limbs.
    static constexpr size_t switches[][4] = {{4, 8, gcd_dot_min, gcd_reduce_min}, {8, 16, gcd_dot_min, gcd_reduce_min},
                                             {16, 40, gcd_dot_min, gcd_reduce_min}, {8, 16, 16, gcd_reduce_min},
                                             {8, 16, 16, 12}};
    for (size_t n : sizes) {
        if (gate::tsan && n >= 400) break;   // ThreadSanitizer: the budget
        for (unsigned kind = 0; kind < 8; ++kind)
            for (const auto &sw : switches) {
                vec a, b;
                const size_t m = kind == 0 && sw[0] == 8 ? std::max<size_t>(n / 2, 1) : n;
                make(kind, n, m, a, b);
                a = trimmed(a), b = trimmed(b);
                if (a.empty() || b.empty()) continue;
                const vec g = run(plan_forced(a.size(), b.size(), sw[0], sw[1], sw[2], sw[3]), a, b);
                CHECK_MSG(g == reference(a, b), "forced leaf %zu finish %zu dots %zu reduce %zu kind %u: %zu x %zu",
                          sw[0], sw[1], sw[2], sw[3], kind, a.size(), b.size());
            }
    }
    // Fibonacci neighbours (the most steps) and g times them.
    for (size_t n : {40, 150, 600}) {
        vec f1, f0;
        fibonacci(n, f1, f0);
        for (const auto &sw : switches) {
            CHECK(run(plan_forced(f1.size(), f0.size(), sw[0], sw[1], sw[2], sw[3]), f1, f0) == vec{1});
            const vec g = random_vec(1 + R.below(30));
            const vec a = mulv(f1, g), b = mulv(f0, g);
            CHECK(run(plan_forced(a.size(), b.size(), sw[0], sw[1], sw[2], sw[3]), a, b) == g);
        }
    }
}

// A pair whose top has a matrix of little reduction: a = 2x + u, b = x + u, x = Q u + g, u = g u' (Q of half the
// pair): the top half's approximate HGCD finds one quotient (the NTT48 levels' application by pieces); gcd(a, b) = g.
static void little(size_t n, vec &a, vec &b, vec &g) {
    g = random_vec(n / 16);
    const vec u = mulv(random_vec(n / 2 - n / 16), g), x = addv(mulv(random_vec(n / 2 - 2), u), g);
    a = addv(addv(x, x), u);
    b = addv(x, u);
}

// The large checks: r = gcd(a, b) for a = g x, b = g y: g | r, r | a, r | b, and r / g a word dividing x and y.
static void known_checks() {
    static constexpr size_t sizes[] = {1025, 1600, 3000, 7000, 20000};
    for (size_t n : sizes)
        for (unsigned kind = 0; kind < 3; ++kind) {
            const size_t gl = kind == 0 ? 1 + R.below(4) : kind == 1 ? n / 3 : n / 10;
            const vec g = random_vec(gl), x = random_vec(n - gl), y = random_vec(kind == 2 ? (n - gl) / 3 : n - gl - 1);
            const vec a = mulv(x, g), b = mulv(y, g);
            const vec r = run(plan_default(a.size(), b.size()), a, b);
            CHECK(!r.empty() && modv(r, g).empty() && modv(a, r).empty() && modv(b, r).empty());
            // The forced small switches agree.
            if (n <= 3000) CHECK(run(plan_forced(a.size(), b.size(), 16, 40), a, b) == r);
            if (n <= 3000) CHECK(run(plan_forced(a.size(), b.size(), 16, 40, 16), a, b) == r);
            if (n <= 3000) CHECK(run(plan_forced(a.size(), b.size(), 16, 40, 16, 0), a, b) == r);
            if (n <= 3000) CHECK(run(plan_forced(a.size(), b.size(), 16, 40, 16, 24), a, b) == r);
        }
    // g times Fibonacci neighbours, and a long quotient inside: gcd(q b + r, b) = gcd(b, r).
    vec f1, f0;
    fibonacci(1200, f1, f0);
    const vec g = random_vec(3);
    const vec a = mulv(f1, g), b = mulv(f0, g);
    CHECK(run(plan_default(a.size(), b.size()), a, b) == g);
    for (size_t n : {2000, 9000}) {
        const vec gg = random_vec(5), y = random_vec(n), z = random_vec(n / 2), q = random_vec(n / 3);
        const vec bb = mulv(y, gg), rr = mulv(z, gg), aa = addv(mulv(q, bb), rr);
        const vec r = run(plan_default(aa.size(), bb.size()), aa, bb);
        CHECK(!r.empty() && modv(r, gg).empty() && modv(aa, r).empty() && modv(bb, r).empty());
        CHECK(run(plan_default(bb.size(), rr.size()), bb, rr) == r);
    }
    // The NTT48 levels (from 98304 limbs; not under the sanitizers): g x and g y, and a matrix of little reduction at
    // the top.
    if (!(gate::asan || gate::tsan)) {
        const size_t n = 140000;
        const vec gg = random_vec(9), aa = mulv(random_vec(n), gg), bb = mulv(random_vec(n - 5), gg);
        const vec r = run(plan_default(aa.size(), bb.size()), aa, bb);
        CHECK(!r.empty() && modv(r, gg).empty() && modv(aa, r).empty() && modv(bb, r).empty());
        vec la, lb, lg;
        little(262144, la, lb, lg);   // where the pair's ring is beyond the room (at 140000 it fits)
        CHECK(run(plan_default(la.size(), lb.size()), la, lb) == lg);
    }
}

static void one_call_checks() {
    frame f(scratch.data(), scratch.size());
    const exec e{f};
    vec g(64), z(5, 0), a = random_vec(5);
    size_t gn = 7;
    CHECK(sbn4::gcd(e, g.data(), gn, z.data(), 5, z.data(), 3).ok() && gn == 0);
    CHECK(sbn4::gcd(e, g.data(), gn, a.data(), 5, z.data(), 5).ok() && gn == 5 && vec(g.begin(), g.begin() + 5) == a);
    CHECK(sbn4::gcd(e, g.data(), gn, z.data(), 0, a.data(), 5).ok() && gn == 5);
    // Top zeros, one- and two-limb operands at any length, the small path.
    for (size_t n : {3, 50, 1024, 1025, 5000}) {
        vec x = random_vec(n);
        x.resize(n + 3, 0);
        for (size_t m : {1, 2, 7}) {
            vec y = random_vec(m);
            vec out(n + 3, canary);
            CHECK(gate::watched([&] { return sbn4::gcd(e, out.data(), gn, x.data(), x.size(), y.data(), m); }, "sbn4::gcd").ok());
            const vec ref = n <= 1024 ? reference(trimmed(x), y) : vec{};
            if (n <= 1024) CHECK(vec(out.begin(), out.begin() + long(gn)) == ref);
            CHECK(gn <= m && std::all_of(out.begin() + long(gn), out.end(), [](limb v) { return v == canary; }));
        }
    }
    // The large path by the one call: a frame below the quote fails with the quote, g untouched.
    const vec x = random_vec(3000), y = random_vec(2900);
    gcd_plan p{};
    CHECK(gcd_query(x.size(), y.size(), mul_limits{}, p).ok());
    vec out(3000, canary);
    frame small(scratch.data(), p.frame_bytes / 2);
    const status st = sbn4::gcd(exec{small}, out.data(), gn, x.data(), x.size(), y.data(), y.size());
    CHECK(st.c == code::insufficient && std::all_of(out.begin(), out.end(), [](limb v) { return v == canary; }));
    CHECK(sbn4::gcd(e, out.data(), gn, x.data(), x.size(), y.data(), y.size()).ok());
    CHECK(vec(out.begin(), out.begin() + long(gn)) == run(p, x, y));
}

// On a team of 2..4 ranks (the process's CPUs, the caller on the first): the HGCD's products on the team's ranks give
// the one-rank results (sanitizers: the first shape alone).
static void team_checks() {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    const unsigned w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
    if (!w) return;
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    team_options to;
    to.cpus = cpus.data();
    to.width = w;
    std::vector<uint8_t> store(team_storage_bytes(to));
    team *t = nullptr;
    CHECK(team_prepare(&t, to, store.data(), store.size()).ok());
    const bool slow = gate::asan || gate::tsan;
    for (size_t n : {4096, 5000, 8192, 24000, 50000}) {
        const vec g = random_vec(1 + R.below(9)), a = mulv(random_vec(n), g), b = mulv(random_vec(n - 3), g);
        gcd_plan pw{};
        CHECK(gcd_query(a.size(), b.size(), mul_limits{0, w}, pw).ok() && pw.threads == w);
        CHECK(pw.worker_stack_bytes <= to.stack_bytes);
        const vec g1 = run(plan_default(a.size(), b.size()), a, b), gw = run(pw, a, b, team_view{t, 0, w});
        CHECK_MSG(gw == g1 && !g1.empty() && modv(g1, g).empty(), "team of %u: %zu limbs", w, n);
        if (slow && n >= 5000) break;
    }
    // Stripe-parallel leaf regressions (long 0/~0 carry chains and transient top-limb drops) + W1 == team.
    for (size_t n : {size_t(400), size_t(480), size_t(800), size_t(1280)}) {
        for (unsigned variant = 0; variant < 3; ++variant) {
            vec a(n), b(n);
            for (size_t i = 0; i < n; ++i) {
                a[i] = (i & 1) ? ~limb(0) : limb(0);
                b[i] = (i & 1) ? limb(0) : ~limb(0);
            }
            if (variant == 1) {
                std::fill(a.begin(), a.begin() + long(n - 36), ~limb(0));
                std::fill(b.begin(), b.begin() + long(n - 36), limb(0));
                b[0] = 1;
            } else if (variant == 2) {
                for (size_t i = n - 40; i < n - 1; ++i) a[i] = R(), b[i] = R();
            }
            a[n - 1] = (variant == 1) ? 1 : (limb(1) << 63) | variant;
            b[n - 1] = (variant == 1) ? 2 : ((limb(1) << 63) + 1);
            gcd_plan pw{};
            if (n <= 480) {
                CHECK(gcd_query_forced(a.size(), b.size(), gcd_method::hgcd, 320, 40, mul_limits{0, w}, pw).ok());
                const vec gw = run(pw, a, b, team_view{t, 0, w});
                CHECK_MSG(gw == reference(a, b), "stripe team %u forced n=%zu var=%u", w, n, variant);
            } else {
                CHECK(gcd_query(a.size(), b.size(), mul_limits{0, w}, pw).ok());
                const vec gw = run(pw, a, b, team_view{t, 0, w});
                const vec g1 = run(plan_default(a.size(), b.size()), a, b);
                CHECK_MSG(gw == g1, "stripe team %u default n=%zu var=%u", w, n, variant);
            }
        }
    }
    // Large common factor near n/2 triggers hgcd() reduction into [gcd_leaf_stripe_min, leaf] before stripe-leaf fallthrough.
    if (w >= 4) {
        for (size_t n : {size_t(2000), size_t(4000), size_t(4096)}) {
            const size_t k = n / 2 + 6;
            const vec gg = random_vec(k), a = mulv(random_vec(n - k), gg), b = mulv(random_vec(n - 5 - k), gg);
            const vec g1 = run(plan_default(a.size(), b.size()), a, b);
            gcd_plan pw{};
            CHECK(gcd_query(a.size(), b.size(), mul_limits{0, w}, pw).ok());
            CHECK_MSG(run(pw, a, b, team_view{t, 0, w}) == g1, "hgcd fallthrough default n=%zu", n);
            for (size_t red : {gcd_reduce_min, size_t(0)}) {
                CHECK(gcd_query_forced(a.size(), b.size(), gcd_method::hgcd, 192, gcd_finish, mul_limits{0, w}, pw,
                                       default_tuning(), gcd_dot_min, red)
                          .ok());
                CHECK_MSG(run(pw, a, b, team_view{t, 0, w}) == g1, "hgcd fallthrough leaf=192 red=%zu n=%zu", red, n);
            }
            if (slow && n > 4000) break;
        }
    }
    if (!slow) {   // the NTT48 levels' application by pieces on the team
        vec a, b, g;
        little(262144, a, b, g);
        gcd_plan pw{};
        CHECK(gcd_query(a.size(), b.size(), mul_limits{0, w}, pw).ok());
        CHECK_MSG(run(pw, a, b, team_view{t, 0, w}) == g, "team of %u: a matrix of little reduction", w);
    }
    team_destroy(t);
    CHECK(sched_setaffinity(0, sizeof set, &set) == 0);
}

// Regressions for subdiv (s > 0, b == 2a, mask < 4) and apply_two_win exact-quote W1 execution.
static void regression_checks() {
    for (unsigned sw = 0; sw < 2; ++sw) {
        vec a = random_vec(16), b = random_vec(16);
        vec u = random_vec(4);
        u[3] = 1, u[2] >>= 2;
        vec v = addv(u, u);
        for (size_t i = 0; i < 4; ++i) a[12 + i] = u[i], b[12 + i] = v[i];
        if (sw) std::swap(a, b);
        const vec ref = reference(a, b);
        CHECK(run(plan_forced(a.size(), b.size(), 4, 8, 16, 12), a, b) == ref);
        CHECK(run(plan_forced(a.size(), b.size(), 4, 8, 16, 0), a, b) == ref);
    }
    for (size_t n : {size_t(4096), size_t(8192)}) {
        const vec a = random_vec(n), b = random_vec(n - 3);
        const vec r = run(plan_default(a.size(), b.size()), a, b);
        CHECK(run(plan_forced(a.size(), b.size(), 96, 768, gcd_dot_min, 0), a, b) == r);
    }
}

int main() {
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const double t0 = gate::seconds();
    forced_checks();
    const double t1 = gate::seconds();
    known_checks();
    const double t2 = gate::seconds();
    one_call_checks();
    regression_checks();
    const double t3 = gate::seconds();
    team_checks();
    std::printf("gcd_gate: forced %.2f s, known %.2f s, one call %.2f s, team %.2f s\n", t1 - t0, t2 - t1, t3 - t2,
                gate::seconds() - t3);
    return gate::finish("gcd_gate");
}
