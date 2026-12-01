// SPDX-License-Identifier: LGPL-3.0-or-later
// The Jacobi symbol (plan/gcd.hpp jacobi_*, docs/design/gcd.md step 6): (a/n) against tests/support/oracle's binary
// Jacobi with the HGCD forced at small switches (leaf 4, 8, 16; finish 8..40; the matrix products by dots from 16
// limbs; the approximate HGCD from 12) and the small method: random, a sharing
// a factor with n (0), a = n, a = 0, n = 1, a longer than n, a shorter than n (its twos and reciprocity first), even
// a, a negative numerator; above 1024 limbs the default plan by multiplicativity, (a b / n) = (a/n) (b/n), and
// (a/n) = ((a mod n) / n), and forced and default plans agree; frames of exactly the quote at a PROT_NONE page; on a
// team of 2..4 ranks the one-rank symbol.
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

static gate::rng R(0x1acb0b11ull);
static uint8_t *guard = nullptr;
static constexpr size_t guard_room = size_t(1) << 30;
static std::vector<uint8_t> scratch(size_t(256) << 20);

static vec trimmed(vec a) {
    while (!a.empty() && !a.back()) a.pop_back();
    return a;
}
static vec random_vec(size_t n) {
    vec x(n);
    for (auto &v : x) v = R();
    if (n) x[n - 1] |= limb(1) << 63;
    return x;
}
static vec odd(vec x) {
    if (!x.empty()) x[0] |= 1;
    return x;
}
static vec mulv(const vec &a, const vec &b) {
    vec r(a.size() + b.size());
    frame f(scratch.data(), scratch.size());
    sbn4::plan::mul_by_rule(exec{f}, r.data(), a.data(), a.size(), b.data(), b.size(), false,
                            sbn4::plan::mul_rule{&default_tuning(), 1, false});
    return trimmed(r);
}
static vec modv(const vec &a, const vec &n) {
    if (a.size() < n.size()) return a;
    vec q(a.size() - n.size() + 1), r(n.size());
    frame f(scratch.data(), scratch.size());
    CHECK(sbn4::divrem(exec{f}, q.data(), r.data(), a.data(), a.size(), n.data(), n.size()).ok());
    return trimmed(r);
}

static int run(const gcd_plan &p, const vec &a, const vec &n, team_view tv = {}) {
    const vec a0 = a, n0 = n;
    CHECK(p.frame_bytes <= guard_room);
    frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const int j = gate::watched([&] { return jacobi_execute(p, exec{f, tv}, a.data(), n.data()); }, "jacobi_execute");
    CHECK(f.used() == 0 && f.peak() <= p.frame_bytes && a == a0 && n == n0);
    return j;
}
static size_t dots = gcd_dot_min, reduces = gcd_reduce_min;   // the forced plans' thresholds
static gcd_plan plan_of(size_t na, size_t nn, int forced, size_t leaf, size_t finish) {
    gcd_plan p{};
    const status st = forced < 0 ? jacobi_query(na, nn, mul_limits{}, p)
                                 : jacobi_query_forced(na, nn, gcd_method(forced), leaf, finish, mul_limits{}, p,
                                                       default_tuning(), dots, reduces);
    CHECK(st.ok());
    if (st.ok() && p.frame_bytes) {
        gcd_plan q{};
        const status s = forced < 0 ? jacobi_query(na, nn, mul_limits{p.frame_bytes - 1, 1}, q)
                                    : jacobi_query_forced(na, nn, gcd_method(forced), leaf, finish,
                                                          mul_limits{p.frame_bytes - 1, 1}, q, default_tuning(), dots,
                                                          reduces);
        CHECK(s.c == code::insufficient && s.needed == p.frame_bytes);
    }
    return p;
}

// Pairs (a, n), n odd, by kind.
static void make(unsigned kind, size_t na, size_t nn, vec &a, vec &n) {
    a = random_vec(na);
    n = odd(random_vec(nn));
    switch (kind) {
    case 1: {   // a common odd factor: 0
        const vec g = odd(random_vec(1 + R.below(std::min(na, nn))));
        a = mulv(random_vec(na > g.size() ? na - g.size() : 1), g);
        n = mulv(odd(random_vec(nn > g.size() ? nn - g.size() : 1)), g);
        break;
    }
    case 2:   // even a (its twos, (2/n))
        a[0] &= ~limb(0) << (1 + R.below(63));
        if (R.below(2) && a.size() > 2) a[0] = 0, a[1] &= ~limb(1);
        break;
    case 3:   // a = n
        a = n;
        break;
    case 4:   // a = n - 2 (near-equal)
        a = n;
        a[0] -= 2;
        a = trimmed(a);
        break;
    }
    a = trimmed(a), n = trimmed(n);
}


// A team of 2..4 ranks on the process's CPUs (the caller on the first), or null.
static team *make_team(unsigned &w, team_options &to, std::vector<uint8_t> &store, std::vector<int> &cpus, cpu_set_t &set) {
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
    if (!w) return nullptr;
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    to.cpus = cpus.data();
    to.width = w;
    store.resize(team_storage_bytes(to));
    team *t = nullptr;
    CHECK(team_prepare(&t, to, store.data(), store.size()).ok());
    return t;
}

// On the team: the one-rank symbol (sanitizers: the first shape alone).
static void team_checks() {
    unsigned w = 0;
    team_options to;
    std::vector<uint8_t> store;
    std::vector<int> cpus;
    cpu_set_t set;
    team *t = make_team(w, to, store, cpus, set);
    if (!t) return;
    const bool slow = gate::asan || gate::tsan;
    for (size_t n : {4096, 5000, 8192, 20000}) {
        const vec m = odd(random_vec(n)), a = random_vec(n + 40);
        gcd_plan pw{};
        CHECK(jacobi_query(a.size(), m.size(), mul_limits{0, w}, pw).ok() && pw.worker_stack_bytes <= to.stack_bytes);
        const int j1 = run(plan_of(a.size(), m.size(), -1, 0, 0), a, m), jw = run(pw, a, m, team_view{t, 0, w});
        CHECK_MSG(jw == j1, "team of %u: %zu limbs", w, n);
        if (slow && n >= 5000) break;
    }
    // Stripe-parallel leaf carry-chain & top-limb drop regression for jacobi on W4 vs W1.
    for (size_t n : {size_t(400), size_t(800)}) {
        vec a(n), m(n);
        for (size_t i = 0; i < n; ++i) a[i] = (i & 1) ? ~limb(0) : limb(0), m[i] = (i & 1) ? limb(0) : ~limb(0);
        m[0] |= 1, a[n - 1] = 1, m[n - 1] = 2;
        gcd_plan pw{};
        if (n < 768) {
            CHECK(jacobi_query_forced(n, n, gcd_method::hgcd, 320, 40, mul_limits{0, w}, pw).ok());
            CHECK_MSG(run(pw, a, m, team_view{t, 0, w}) == oracle::jacobi(a.data(), a.size(), m.data(), m.size()),
                      "stripe team %u forced jacobi n=%zu", w, n);
        } else {
            CHECK(jacobi_query(n, n, mul_limits{0, w}, pw).ok());
            CHECK_MSG(run(pw, a, m, team_view{t, 0, w}) == run(plan_of(n, n, -1, 0, 0), a, m),
                      "stripe team %u default jacobi n=%zu", w, n);
        }
    }
    // Large common odd factor near n/2 triggers hgcd() reduction into [gcd_leaf_stripe_min, leaf] before stripe-leaf fallthrough.
    if (w >= 4) {
        for (size_t n : {size_t(2000), size_t(4000), size_t(4096)}) {
            const size_t k = n / 2 + 6;
            const vec gg = odd(random_vec(k)), a = mulv(random_vec(n - k), gg), m = mulv(odd(random_vec(n - 5 - k)), gg);
            gcd_plan pw{};
            CHECK(jacobi_query(a.size(), m.size(), mul_limits{0, w}, pw).ok());
            CHECK_MSG(run(pw, a, m, team_view{t, 0, w}) == 0, "hgcd fallthrough jacobi default n=%zu", n);
            for (size_t red : {gcd_reduce_min, size_t(0)}) {
                CHECK(jacobi_query_forced(a.size(), m.size(), gcd_method::hgcd, 192, gcd_finish, mul_limits{0, w}, pw,
                                          default_tuning(), gcd_dot_min, red)
                          .ok());
                CHECK_MSG(run(pw, a, m, team_view{t, 0, w}) == 0, "hgcd fallthrough jacobi leaf=192 red=%zu n=%zu", red,
                          n);
            }
            if (slow && n > 4000) break;
        }
    }
    team_destroy(t);
    CHECK(sched_setaffinity(0, sizeof set, &set) == 0);
}

int main() {
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const double t0 = gate::seconds();
    static constexpr size_t switches[][2] = {{4, 8}, {8, 16}, {16, 40}};
    unsigned zeros = 0;
    for (size_t n : {9, 17, 40, 64, 130, 300, 600})
        for (unsigned kind = 0; kind < 5; ++kind)
            for (int shape = 0; shape < 3; ++shape) {   // na = nn, na > nn, na < nn
                const size_t na = shape == 1 ? n + 1 + R.below(n) : shape == 2 ? std::max<size_t>(1, n / 2) : n;
                vec a, m;
                make(kind, na, n, a, m);
                if (a.empty()) continue;
                const int ref = oracle::jacobi(a.data(), a.size(), m.data(), m.size());
                zeros += ref == 0;
                if (std::max(a.size(), m.size()) <= gcd_small_max)
                    CHECK_MSG(run(plan_of(a.size(), m.size(), 0, gcd_leaf, gcd_finish), a, m) == ref,
                              "small kind %u %zu/%zu", kind, a.size(), m.size());
                for (const auto &sw : switches)
                    CHECK_MSG(run(plan_of(a.size(), m.size(), 1, sw[0], sw[1]), a, m) == ref,
                              "forced %zu/%zu kind %u: %zu / %zu", sw[0], sw[1], kind, a.size(), m.size());
                if (n >= 130) {   // the matrix products by dots from 16 limbs, then also the approximate HGCD from 12
                    dots = 16;
                    CHECK_MSG(run(plan_of(a.size(), m.size(), 1, 8, 16), a, m) == ref, "dots kind %u: %zu / %zu", kind,
                              a.size(), m.size());
                    reduces = 12;
                    CHECK_MSG(run(plan_of(a.size(), m.size(), 1, 8, 16), a, m) == ref, "appr kind %u: %zu / %zu", kind,
                              a.size(), m.size());
                    dots = gcd_dot_min, reduces = gcd_reduce_min;
                }
            }
    CHECK(zeros >= 20);
    const double t1 = gate::seconds();
    // The default plan above 1024 limbs: multiplicativity and the reduction mod n; forced and default agree.
    // A zero symbol is checked by the GCD (random operands share a small odd factor about a fifth of the time).
    auto coprime = [](const vec &x, const vec &y) {
        frame f(scratch.data(), scratch.size());
        vec g(std::min(x.size(), y.size()));
        size_t gn = 0;
        CHECK(sbn4::gcd(exec{f}, g.data(), gn, x.data(), x.size(), y.data(), y.size()).ok());
        return gn == 1 && g[0] == 1;
    };
    unsigned nonzero = 0;
    for (unsigned sw = 0; sw < 2; ++sw) {   // subdiv (s > 0, b == 2a, mask < 4) observer regression
        vec a = random_vec(16), m = odd(random_vec(16)), u = random_vec(4);
        u[3] = 1, u[2] >>= 2;
        vec v(4);
        oracle::add_n(v.data(), u.data(), u.data(), 4, 0);
        for (size_t i = 0; i < 4; ++i) a[12 + i] = sw ? v[i] : u[i], m[12 + i] = sw ? u[i] : v[i];
        const int ref = oracle::jacobi(a.data(), a.size(), m.data(), m.size());
        dots = 16, reduces = 12;
        CHECK_MSG(run(plan_of(a.size(), m.size(), 1, 4, 8), a, m) == ref, "subdiv appr jacobi sw=%u", sw);
        reduces = 0;
        CHECK_MSG(run(plan_of(a.size(), m.size(), 1, 4, 8), a, m) == ref, "subdiv hgcd jacobi sw=%u", sw);
        dots = gcd_dot_min, reduces = gcd_reduce_min;
    }
    for (size_t n : {1100, 1100, 1100, 3000, 3000, 4096, 12000, 12000}) {
        const vec m = odd(random_vec(n)), a = random_vec(n - 7), b = random_vec(n / 2 + 3), ab = mulv(a, b);
        const int ja = run(plan_of(a.size(), m.size(), -1, 0, 0), a, m);
        const int jb = run(plan_of(b.size(), m.size(), -1, 0, 0), b, m);
        const int jab = run(plan_of(ab.size(), m.size(), -1, 0, 0), ab, m);
        CHECK_MSG(jab == ja * jb, "multiplicative at %zu: %d %d %d", n, ja, jb, jab);
        CHECK((ja != 0) == coprime(a, m) && (jb != 0) == coprime(b, m));
        nonzero += ja && jb;
        const vec r = modv(ab, m);
        CHECK(run(plan_of(r.size(), m.size(), -1, 0, 0), r, m) == jab);
        if (n <= 3000) CHECK(run(plan_of(a.size(), m.size(), 1, 16, 40), a, m) == ja);
        // A common factor: 0.
        const vec g = odd(random_vec(5)), ag = mulv(a, g), mg = mulv(m, g);
        CHECK(run(plan_of(ag.size(), mg.size(), -1, 0, 0), ag, mg) == 0);
    }
    CHECK(nonzero >= 3);
    // The one call: zeros, n = 1, signs, the small path against the oracle.
    {
        frame f(scratch.data(), scratch.size());
        const exec e{f};
        int j = 7;
        const vec z(3, 0), one{1}, m = odd(random_vec(4)), a = random_vec(3);
        CHECK(sbn4::jacobi(e, j, z.data(), 3, false, one.data(), 1).ok() && j == 1);
        CHECK(sbn4::jacobi(e, j, z.data(), 3, false, m.data(), 4).ok() && j == 0);
        CHECK(sbn4::jacobi(e, j, a.data(), 3, false, one.data(), 1).ok() && j == 1);
        for (unsigned t = 0; t < 300; ++t) {
            vec u = random_vec(1 + R.below(6)), v = odd(random_vec(1 + R.below(6)));
            u[0] >>= R.below(64);
            u = trimmed(u);
            const bool neg = R.below(2);
            CHECK(gate::watched([&] { return sbn4::jacobi(e, j, u.data(), u.size(), neg, v.data(), v.size()); }, "sbn4::jacobi").ok());
            const int ref = oracle::jacobi(u.data(), u.size(), v.data(), v.size());
            CHECK(j == (neg && (v[0] & 2) ? -ref : ref));
        }
        // Explicit 1-word and 2-word jacobi / kronecker coverage (including 2^128 - 1 and even denominators)
        for (unsigned t = 0; t < 200; ++t) {
            const size_t na = 1 + R.below(2), nn = 1 + R.below(2);
            vec u = t < 2 ? vec(na, ~limb(0)) : trimmed(random_vec(na));
            vec v = t == 0 ? vec(nn, ~limb(0)) : trimmed(odd(random_vec(nn)));
            if (u.empty()) continue;
            const bool aneg = R.below(2);
            int jo = 7, ko = 7;
            CHECK(sbn4::jacobi(e, jo, u.data(), u.size(), aneg, v.data(), v.size()).ok());
            CHECK(sbn4::kronecker(e, ko, u.data(), u.size(), aneg, v.data(), v.size(), false).ok());
            const int ref = oracle::jacobi(u.data(), u.size(), v.data(), v.size());
            const int exp_j = (aneg && (v[0] & 2)) ? -ref : ref;
            CHECK(jo == exp_j && ko == exp_j);
        }
    }
    const double t2 = gate::seconds();
    team_checks();
    // kronecker: exhaustive [-64, 64] x [-64, 64], zero/sign/even/large multi-limb (< gcd_hgcd_min and > 400 limbs), insufficient room
    {
        auto ref_kron_prime = [](int a, int p) {
            if (p == 2) return (a & 1) == 0 ? 0 : (((a & 7) == 3 || (a & 7) == 5) ? -1 : 1);
            int r = ((a % p) + p) % p;
            if (r == 0) return 0;
            int res = 1;
            for (int e = (p - 1) / 2; e; e >>= 1, r = (r * r) % p)
                if (e & 1) res = (res * r) % p;
            return res == 1 ? 1 : -1;
        };
        auto ref_kron = [&](int a, int n) -> int {
            if (n == 0) return (a == 1 || a == -1) ? 1 : 0;
            if (a == 0) return (n == 1 || n == -1) ? 1 : 0;
            int s = (n < 0 && a < 0) ? -1 : 1;
            int nu = n < 0 ? -n : n;
            while ((nu & 1) == 0) s *= ref_kron_prime(a, 2), nu >>= 1;
            for (int p = 3; p * p <= nu; p += 2)
                while (nu % p == 0) s *= ref_kron_prime(a, p), nu /= p;
            if (nu > 1) s *= ref_kron_prime(a, nu);
            return s;
        };
        frame f(scratch.data(), scratch.size());
        const exec e{f};
        for (int a = -64; a <= 64; ++a)
            for (int n = -64; n <= 64; ++n) {
                const limb av = limb(a < 0 ? -a : a), nv = limb(n < 0 ? -n : n);
                int k = 9;
                CHECK(sbn4::kronecker(e, k, &av, av ? 1 : 0, a < 0, &nv, nv ? 1 : 0, n < 0).ok());
                CHECK(k == ref_kron(a, n));
            }
        // Multi-limb even/negative/HGCD Kronecker + multiplicativity + zero-limb stripping
        for (size_t nsz : {size_t(10), size_t(450)}) {
            const vec a = random_vec(nsz), b = random_vec(nsz / 2 + 1), ab = mulv(a, b);
            vec n_odd = odd(random_vec(nsz)), n_even(nsz + 2, 0);
            const unsigned sh = 3 + unsigned(R.below(60));
            for (size_t i = 0; i < nsz; ++i) {
                n_even[1 + i] |= n_odd[i] << sh;
                n_even[2 + i] |= n_odd[i] >> (64 - sh);
            }
            const vec ne = trimmed(n_even);
            int ka = 0, kb = 0, kab = 0, jo = 0;
            CHECK(sbn4::jacobi(e, jo, a.data(), a.size(), false, n_odd.data(), n_odd.size()).ok());
            CHECK(sbn4::kronecker(e, ka, a.data(), a.size(), false, ne.data(), ne.size(), false).ok());
            CHECK(sbn4::kronecker(e, kb, b.data(), b.size(), false, ne.data(), ne.size(), false).ok());
            CHECK(sbn4::kronecker(e, kab, ab.data(), ab.size(), false, ne.data(), ne.size(), false).ok());
            CHECK(kab == ka * kb);
            const int two_sign = (sh & 1) && ((a[0] & 7) == 3 || (a[0] & 7) == 5) ? -1 : 1;
            CHECK(ka == ((a[0] & 1) ? two_sign * jo : 0));
            int kneg = 0;
            CHECK(sbn4::kronecker(e, kneg, a.data(), a.size(), true, ne.data(), ne.size(), true).ok());
            int ka_neg = 0;
            CHECK(sbn4::kronecker(e, ka_neg, a.data(), a.size(), true, ne.data(), ne.size(), false).ok());
            CHECK(kneg == -ka_neg);
        }
        // Insufficient frame for > gcd_hgcd_min even denominator
        frame tiny(scratch.data(), 256);
        const vec big_a = random_vec(420);
        vec big_n = odd(random_vec(420));
        big_n.insert(big_n.begin(), 0);
        int dummy = 0;
        const status st_ins = sbn4::kronecker(exec{tiny}, dummy, big_a.data(), big_a.size(), false, big_n.data(), big_n.size(), false);
        CHECK(st_ins.c == code::insufficient);
    }
    std::printf("jacobi_gate: small and forced %.2f s, default %.2f s, team %.2f s\n", t1 - t0, t2 - t1,
                gate::seconds() - t2);
    return gate::finish("jacobi_gate");
}
