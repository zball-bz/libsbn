// SPDX-License-Identifier: LGPL-3.0-or-later
// The extended GCD (plan/gcd.hpp gcdext_*, docs/design/gcd.md step 5): g = x a + y b checked by the identity with
// tests/support/oracle's schoolbook products, g against the oracle's binary GCD, and GMP mpz_gcdext's bounds |x| <=
// b / (2g), |y| <= a / (2g) (1 for the exceptions a = b, b = 2g, a = 2g), which make (x, y) unique. The Lehmer method
// (to 768 limbs by default), the HGCD forced at small switches (leaf 4, 8, 16; finish 8..40), the default plan above
// 768 limbs (and forced with the matrix products by dots from 16 limbs, the approximate HGCD from 12); random, common
// factors, Fibonacci
// neighbours, equal, near-equal, multiples, unbalanced either way, long
// quotients inside, powers of two; every want (x, y, both, neither: the wanted cofactors equal both's); frames of
// exactly the quote at a PROT_NONE page; inputs preserved; the one call's zeros; on a team of 2..4 ranks the one-rank
// cofactors.
#include "api/gcd.hpp"
#include "api/mul.hpp"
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

static gate::rng R(0x3e8d21c5ull);
static uint8_t *guard = nullptr;
static constexpr size_t guard_room = size_t(1) << 30;
static constexpr limb canary = 0x5a5a5a5a5a5a5a5aull;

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
    if (a.empty() || b.empty()) return {};
    vec r(a.size() + b.size());
    oracle::mul(r.data(), a.data(), a.size(), b.data(), b.size());
    return trimmed(r);
}
static int cmpv(const vec &a, const vec &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
static vec addv(const vec &a, const vec &b) {
    const vec &l = a.size() >= b.size() ? a : b, &s = a.size() >= b.size() ? b : a;
    vec t(l.size(), 0), r(l.size() + 1);
    std::copy(s.begin(), s.end(), t.begin());
    r[l.size()] = oracle::add_n(r.data(), l.data(), t.data(), l.size(), 0);
    return trimmed(r);
}
static vec subv(const vec &a, const vec &b) {   // a >= b
    vec t(a.size(), 0), r(a.size());
    std::copy(b.begin(), b.end(), t.begin());
    CHECK(!oracle::sub_n(r.data(), a.data(), t.data(), a.size(), 0));
    return trimmed(r);
}
static vec shl1(const vec &a) { return addv(a, a); }
static vec reference(const vec &a, const vec &b) {
    vec g(std::max(a.size(), b.size()) + 1);
    g.resize(oracle::gcd(g.data(), a.data(), a.size(), b.data(), b.size()));
    return g;
}

struct result {
    vec g, x, y;
    bool xneg = false, yneg = false;
};

// By the plan in a frame of exactly its quote; the outputs' untouched limbs and the inputs checked.
static result run(const gcd_plan &p, const vec &a, const vec &b, team_view tv = {}) {
    result r;
    vec g(std::min(a.size(), b.size()) + 2, canary), x(b.size() + 2, canary), y(a.size() + 2, canary);
    signed_limbs xs{x.data(), 0, false}, ys{y.data(), 0, false};
    const vec a0 = a, b0 = b;
    CHECK(p.frame_bytes <= guard_room);
    frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const size_t gn = gate::watched([&] { return gcdext_execute(p, exec{f, tv}, g.data(), &xs, &ys, a.data(), b.data()); },
                                    "gcdext_execute");
    CHECK(f.used() == 0 && f.peak() <= p.frame_bytes && a == a0 && b == b0);
    CHECK(std::all_of(g.begin() + long(gn), g.end(), [](limb v) { return v == canary; }));
    r.g.assign(g.begin(), g.begin() + long(gn));
    if (p.want & gcdext_x) {
        CHECK(xs.n <= b.size() && std::all_of(x.begin() + long(xs.n), x.end(), [](limb v) { return v == canary; }));
        r.x.assign(x.begin(), x.begin() + long(xs.n)), r.xneg = xs.negative;
    } else {
        CHECK(std::all_of(x.begin(), x.end(), [](limb v) { return v == canary; }));
    }
    if (p.want & gcdext_y) {
        CHECK(ys.n <= a.size() && std::all_of(y.begin() + long(ys.n), y.end(), [](limb v) { return v == canary; }));
        r.y.assign(y.begin(), y.begin() + long(ys.n)), r.yneg = ys.negative;
    } else {
        CHECK(std::all_of(y.begin(), y.end(), [](limb v) { return v == canary; }));
    }
    return r;
}

// x a + y b = g, the bounds, and g = the reference when given.
static void check(const vec &a, const vec &b, const result &r, const vec *ref, const char *what) {
    const vec xa = mulv(r.x, a), yb = mulv(r.y, b);
    bool identity;
    if (r.x.empty() || r.y.empty()) identity = (r.x.empty() ? (!r.yneg && yb == r.g) : (!r.xneg && xa == r.g));
    else if (r.xneg == r.yneg) identity = false;
    else identity = r.xneg ? (cmpv(yb, xa) >= 0 && subv(yb, xa) == r.g) : (cmpv(xa, yb) >= 0 && subv(xa, yb) == r.g);
    CHECK_MSG(identity, "%s: x a + y b = g (%zu x %zu)", what, a.size(), b.size());
    if (ref) CHECK_MSG(r.g == *ref, "%s: g (%zu x %zu)", what, a.size(), b.size());
    // |x| <= b / (2g) unless |x| <= 1; |y| <= a / (2g) unless |y| <= 1.
    const vec gx = shl1(mulv(r.g, r.x)), gy = shl1(mulv(r.g, r.y));
    CHECK_MSG(cmpv(r.x, vec{1}) <= 0 || cmpv(gx, b) <= 0, "%s: |x| bound (%zu x %zu)", what, a.size(), b.size());
    CHECK_MSG(cmpv(r.y, vec{1}) <= 0 || cmpv(gy, a) <= 0, "%s: |y| bound (%zu x %zu)", what, a.size(), b.size());
    if (a == b) CHECK(r.x.empty() && r.y == vec{1} && !r.yneg);
}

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
    case 2:
        b = a;
        break;
    case 3: {   // near-equal
        b = a;
        limb c = 1 + R.below(1000);
        for (size_t i = 0; i < b.size() && c; ++i) {
            b[i] += c;
            c = b[i] < c;
        }
        b = trimmed(b);
        break;
    }
    case 4:   // a multiple: a = k b
        a = mulv(b, random_vec(1 + R.below(3)));
        break;
    case 5: {   // a long quotient inside a balanced pair
        const size_t k = std::max<size_t>(n / 3, 2), mu = n > k + 1 ? n - k : 2;
        const vec u = random_vec(mu), v = random_vec(mu - 1), Q = random_vec(k);
        b = addv(mulv(Q, u), v);
        a = addv(b, u);
        break;
    }
    case 6:   // powers of two
        a = vec(n, 0), b = vec(m, 0);
        a[n - 1] = limb(1) << R.below(64);
        b[R.below(m)] = limb(1) << R.below(64);
        b = trimmed(b);
        break;
    case 7: {   // b = 2 g, a = (2k + 1) g: the exceptions
        const vec g = random_vec(std::max<size_t>(m / 2, 1));
        b = shl1(g);
        a = addv(mulv(shl1(g), random_vec(std::max<size_t>(n > m ? n - m : 1, 1))), g);
        break;
    }
    }
    a = trimmed(a), b = trimmed(b);
}

static size_t dots = gcd_dot_min, reduces = gcd_reduce_min;   // the forced plans' thresholds
static gcd_plan plan_of(size_t na, size_t nb, unsigned want, int forced, size_t leaf, size_t finish) {
    gcd_plan p{};
    const status st = forced < 0 ? gcdext_query(na, nb, want, mul_limits{}, p)
                                 : gcdext_query_forced(na, nb, want, gcd_method(forced), leaf, finish, mul_limits{}, p,
                                                       default_tuning(), dots, reduces);
    CHECK(st.ok());
    if (st.ok() && p.frame_bytes) {
        gcd_plan q{};
        const status s = forced < 0 ? gcdext_query(na, nb, want, mul_limits{p.frame_bytes - 1, 1}, q)
                                    : gcdext_query_forced(na, nb, want, gcd_method(forced), leaf, finish,
                                                          mul_limits{p.frame_bytes - 1, 1}, q, default_tuning(), dots,
                                                          reduces);
        CHECK(s.c == code::insufficient && s.needed == p.frame_bytes);
    }
    return p;
}

static void case_of(const vec &a, const vec &b, int forced, size_t leaf, size_t finish, bool with_ref) {
    if (a.empty() || b.empty()) return;
    const vec ref = with_ref ? reference(a, b) : vec{};
    const result r = run(plan_of(a.size(), b.size(), 3, forced, leaf, finish), a, b);
    check(a, b, r, with_ref ? &ref : nullptr, forced < 0 ? "default" : forced == 0 ? "lehmer" : "hgcd");
    // Each want gives the same cofactors.
    const unsigned w = unsigned(R.below(3));   // neither, x or y
    const result s = run(plan_of(a.size(), b.size(), w, forced, leaf, finish), a, b);
    CHECK(s.g == r.g);
    if (w & gcdext_x) CHECK(s.x == r.x && s.xneg == r.xneg);
    if (w & gcdext_y) CHECK(s.y == r.y && s.yneg == r.yneg);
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

// On the team: the one-rank cofactors (sanitizers: the first shape alone).
static void team_checks() {
    unsigned w = 0;
    team_options to;
    std::vector<uint8_t> store;
    std::vector<int> cpus;
    cpu_set_t set;
    team *t = make_team(w, to, store, cpus, set);
    if (!t) return;
    const bool slow = gate::asan || gate::tsan;
    for (size_t n : {4000, 8192, 16000}) {
        vec a, b;
        make(n == 4000 ? 1 : 0, n, n - 5, a, b);
        gcd_plan pw{};
        CHECK(gcdext_query(a.size(), b.size(), 3, mul_limits{0, w}, pw).ok() && pw.worker_stack_bytes <= to.stack_bytes);
        const result r1 = run(plan_of(a.size(), b.size(), 3, -1, 0, 0), a, b), rw = run(pw, a, b, team_view{t, 0, w});
        CHECK_MSG(rw.g == r1.g && rw.x == r1.x && rw.y == r1.y && rw.xneg == r1.xneg && rw.yneg == r1.yneg,
                  "team of %u: %zu limbs", w, n);
        if (slow) break;
    }
    // Stripe-parallel leaf carry-chain & top-limb drop regression on W4 vs W1 (forced leaf=320 and default).
    for (size_t n : {size_t(400), size_t(800)}) {
        vec a(n), b(n);
        for (size_t i = 0; i < n; ++i) a[i] = (i & 1) ? ~limb(0) : limb(0), b[i] = (i & 1) ? limb(0) : ~limb(0);
        a[n - 1] = 1, b[n - 1] = 2;
        gcd_plan pw{}, p1{};
        if (n < 768) {
            CHECK(gcdext_query_forced(n, n, 3, gcd_method::hgcd, 320, 64, mul_limits{0, w}, pw).ok());
            CHECK(gcdext_query_forced(n, n, 3, gcd_method::hgcd, 320, 64, mul_limits{}, p1).ok());
        } else {
            CHECK(gcdext_query(n, n, 3, mul_limits{0, w}, pw).ok());
            CHECK(gcdext_query(n, n, 3, mul_limits{}, p1).ok());
        }
        const result r1 = run(p1, a, b), rw = run(pw, a, b, team_view{t, 0, w});
        const vec ref = reference(a, b);
        check(a, b, r1, &ref, "stripe-w1");
        CHECK_MSG(rw.g == r1.g && rw.x == r1.x && rw.y == r1.y && rw.xneg == r1.xneg && rw.yneg == r1.yneg,
                  "stripe team %u gcdext n=%zu", w, n);
    }
    if (!slow) {   // NTT48 tier + deferred-column forward_mac2: Bezout identity and W1 == team
        const size_t n = 140000;
        const vec a = random_vec(n), b = random_vec(n - 5);
        gcd_plan p1{}, pw{};
        CHECK(gcdext_query(a.size(), b.size(), 3, mul_limits{}, p1).ok());
        CHECK(gcdext_query(a.size(), b.size(), 3, mul_limits{0, w}, pw).ok() && pw.worker_stack_bytes <= to.stack_bytes);
        const result r1 = run(p1, a, b), rw = run(pw, a, b, team_view{t, 0, w});
        CHECK_MSG(rw.g == r1.g && rw.x == r1.x && rw.y == r1.y && rw.xneg == r1.xneg && rw.yneg == r1.yneg,
                  "team of %u: NTT48 %zu limbs", w, n);
        std::vector<uint8_t> mulbuf(size_t(64) << 20);
        frame mf(mulbuf.data(), mulbuf.size());
        const exec me{mf, team_view{t, 0, w}};
        vec xa(r1.x.size() + a.size(), 0), yb(r1.y.size() + b.size(), 0);
        if (!r1.x.empty()) CHECK(sbn4::mul(me, xa.data(), a.data(), a.size(), r1.x.data(), r1.x.size()).ok());
        if (!r1.y.empty()) CHECK(sbn4::mul(me, yb.data(), b.data(), b.size(), r1.y.data(), r1.y.size()).ok());
        xa = trimmed(xa), yb = trimmed(yb);
        const bool id = r1.x.empty() || r1.y.empty()
                            ? (r1.x.empty() ? (!r1.yneg && yb == r1.g) : (!r1.xneg && xa == r1.g))
                            : (r1.xneg != r1.yneg &&
                               (r1.xneg ? (cmpv(yb, xa) >= 0 && subv(yb, xa) == r1.g)
                                        : (cmpv(xa, yb) >= 0 && subv(xa, yb) == r1.g)));
        CHECK_MSG(id, "NTT48 gcdext Bezout identity (%zu limbs)", n);
    }
    team_destroy(t);
    CHECK(sched_setaffinity(0, sizeof set, &set) == 0);
}

int main() {
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const double t0 = gate::seconds();
    // Lehmer (the small method) and the HGCD forced at small switches.
    static constexpr size_t sizes[] = {1, 2, 3, 5, 9, 17, 40, 64, 130, 300, 600};
    static constexpr size_t switches[][2] = {{4, 8}, {8, 16}, {16, 40}};
    for (size_t n : sizes)
        for (unsigned kind = 0; kind < 8; ++kind) {
            vec a, b;
            const size_t m = kind == 0 ? std::max<size_t>(1, n - R.below(n)) : n;
            make(kind, n, m, a, b);
            case_of(a, b, 0, gcd_leaf, gcd_finish, true);
            case_of(b, a, 0, gcd_leaf, gcd_finish, true);
            if (n >= 9)
                for (const auto &sw : switches) case_of(a, b, 1, sw[0], sw[1], true);
            if (n >= 130 && (n == 130 || !(gate::tsan || gate::asan))) {   // dots from 16 limbs, then the approximate HGCD from 12
                dots = 16;
                case_of(a, b, 1, 8, 16, true);
                reduces = 12;
                case_of(a, b, 1, 8, 16, true);
                dots = gcd_dot_min, reduces = gcd_reduce_min;
            }
        }
    const double t1 = gate::seconds();
    // The default plan above the Lehmer method; unbalanced either way, plus subdiv (s > 0, b == 2a) and 4096 exact-quote.
    for (unsigned sw = 0; sw < 2; ++sw) {
        vec a = random_vec(16), b = random_vec(16), u = random_vec(4);
        u[3] = 1, u[2] >>= 2;
        vec v = addv(u, u);
        for (size_t i = 0; i < 4; ++i) a[12 + i] = u[i], b[12 + i] = v[i];
        if (sw) std::swap(a, b);
        dots = 16, reduces = 12;
        case_of(a, b, 1, 4, 8, true);
        reduces = 0;
        case_of(a, b, 1, 4, 8, true);
        dots = gcd_dot_min, reduces = gcd_reduce_min;
    }
    for (size_t n : {800, 1500, 3000, 4096})
        for (unsigned kind : {0u, 1u, 3u, 5u, 7u}) {
            if (gate::tsan && (n >= 3000 || (n == 1500 && kind))) continue;   // ThreadSanitizer: the budget
            vec a, b;
            make(kind, n, kind == 0 ? n - 100 : n, a, b);
            case_of(a, b, -1, 0, 0, n <= 1500);
            if (kind == 0) case_of(b, a, -1, 0, 0, false);
        }
    // The one call: zeros, equal values, one-limb operands.
    {
        static std::vector<uint8_t> scratch(size_t(64) << 20);
        frame f(scratch.data(), scratch.size());
        const exec e{f};
        vec g(8), x(8, canary), y(8, canary), z(3, 0), a = random_vec(3);
        signed_limbs xs{x.data(), 0, false}, ys{y.data(), 0, false};
        size_t gn = 9;
        CHECK(sbn4::gcdext(e, g.data(), gn, &xs, &ys, z.data(), 3, z.data(), 3).ok() && gn == 0 && xs.n == 0 && ys.n == 0);
        CHECK(sbn4::gcdext(e, g.data(), gn, &xs, &ys, a.data(), 3, z.data(), 2).ok() && gn == 3 && xs.n == 1 &&
              x[0] == 1 && ys.n == 0);
        CHECK(sbn4::gcdext(e, g.data(), gn, &xs, &ys, z.data(), 2, a.data(), 3).ok() && gn == 3 && xs.n == 0 &&
              ys.n == 1 && y[0] == 1);
        CHECK(sbn4::gcdext(e, g.data(), gn, &xs, &ys, a.data(), 3, a.data(), 3).ok() && gn == 3 && xs.n == 0 &&
              ys.n == 1 && y[0] == 1 && !ys.negative);
        // The one call's machine-stack frame holds the Lehmer method's quote for every shape to gcdext_small_max.
        uint64_t worst = 0;
        for (size_t m1 = 1; m1 <= gcdext_small_max; m1 += m1 < 8 ? 1 : 7)
            for (size_t m2 = 1; m2 <= gcdext_small_max; m2 += m2 < 8 ? 1 : 5) {
                gcd_plan q{};
                CHECK(gcdext_query_forced(m1, m2, 3, gcd_method::small, gcd_leaf, gcd_finish, mul_limits{}, q).ok());
                worst = std::max(worst, q.frame_bytes);
            }
        CHECK_MSG(worst <= gcdext_small_frame, "the small frame %zu below the quote %llu", gcdext_small_frame,
                  (unsigned long long)worst);
        for (size_t m : {2, 3, 7, 50, 112})   // the one call's small path against the plan's
            for (unsigned t = 0; t < 4; ++t) {
                vec u, v;
                make(t, m, m > t ? m - t : 1, u, v);
                if (u.empty() || v.empty() || std::max(u.size(), v.size()) > gcdext_small_max) continue;
                vec g1(u.size() + 2), x1(v.size() + 2), y1(u.size() + 2);
                signed_limbs a1{x1.data(), 0, false}, b1{y1.data(), 0, false};
                CHECK(gate::watched([&] { return sbn4::gcdext(e, g1.data(), gn, &a1, &b1, u.data(), u.size(), v.data(), v.size()); },
                                    "sbn4::gcdext").ok());
                const result r = run(plan_of(u.size(), v.size(), 3, 0, gcd_leaf, gcd_finish), u, v);
                CHECK(vec(g1.begin(), g1.begin() + long(gn)) == r.g && vec(x1.begin(), x1.begin() + long(a1.n)) == r.x &&
                      vec(y1.begin(), y1.begin() + long(b1.n)) == r.y && a1.negative == r.xneg && b1.negative == r.yneg);
            }
        for (unsigned t = 0; t < 200; ++t) {
            vec u{R() >> R.below(63)}, v{R() >> R.below(63)};
            u = trimmed(u), v = trimmed(v);
            if (u.empty() || v.empty()) continue;
            CHECK(sbn4::gcdext(e, g.data(), gn, &xs, &ys, u.data(), 1, v.data(), 1).ok());
            result r;
            r.g.assign(g.begin(), g.begin() + long(gn));
            r.x.assign(x.begin(), x.begin() + long(xs.n)), r.xneg = xs.negative;
            r.y.assign(y.begin(), y.begin() + long(ys.n)), r.yneg = ys.negative;
            const vec ref = reference(u, v);
            check(u, v, r, &ref, "word");
        }
    }
    const double t2 = gate::seconds();
    team_checks();
    std::printf("gcdext_gate: small and forced %.2f s, default %.2f s, team %.2f s\n", t1 - t0, t2 - t1,
                gate::seconds() - t2);
    return gate::finish("gcdext_gate");
}
