// SPDX-License-Identifier: LGPL-3.0-or-later
// The Jacobi symbol (plan/gcd.hpp jacobi_*, docs/design/gcd.md step 6): (a/n) against tests/support/oracle's binary
// Jacobi with the HGCD forced at small switches (leaf 4, 8, 16; finish 8..40) and the small method: random, a sharing
// a factor with n (0), a = n, a = 0, n = 1, a longer than n, a shorter than n (its twos and reciprocity first), even
// a, a negative numerator; above 1024 limbs the default plan by multiplicativity, (a b / n) = (a/n) (b/n), and
// (a/n) = ((a mod n) / n), and forced and default plans agree; frames of exactly the quote at a PROT_NONE page.
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <algorithm>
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

static int run(const gcd_plan &p, const vec &a, const vec &n) {
    const vec a0 = a, n0 = n;
    CHECK(p.frame_bytes <= guard_room);
    frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const int j = jacobi_execute(p, exec{f}, a.data(), n.data());
    CHECK(f.used() == 0 && f.peak() <= p.frame_bytes && a == a0 && n == n0);
    return j;
}
static gcd_plan plan_of(size_t na, size_t nn, int forced, size_t leaf, size_t finish) {
    gcd_plan p{};
    const status st = forced < 0 ? jacobi_query(na, nn, mul_limits{}, p)
                                 : jacobi_query_forced(na, nn, gcd_method(forced), leaf, finish, mul_limits{}, p);
    CHECK(st.ok());
    if (st.ok() && p.frame_bytes) {
        gcd_plan q{};
        const status s = forced < 0 ? jacobi_query(na, nn, mul_limits{p.frame_bytes - 1, 1}, q)
                                    : jacobi_query_forced(na, nn, gcd_method(forced), leaf, finish,
                                                          mul_limits{p.frame_bytes - 1, 1}, q);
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
    for (size_t n : {1100, 1100, 1100, 3000, 3000, 12000, 12000}) {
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
            CHECK(sbn4::jacobi(e, j, u.data(), u.size(), neg, v.data(), v.size()).ok());
            const int ref = oracle::jacobi(u.data(), u.size(), v.data(), v.size());
            CHECK(j == (neg && (v[0] & 2) ? -ref : ref));
        }
    }
    std::printf("jacobi_gate: small and forced %.2f s, default %.2f s\n", t1 - t0, gate::seconds() - t1);
    return gate::finish("jacobi_gate");
}
