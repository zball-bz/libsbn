// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Integer (cxx/integer.hpp), step 1: values against __int128 below 2^62 (every operation and sign), the ring and
// division identities on random values of 0 .. 3000 limbs (a + b - b = a, a + b = b + a, a b = b a, a (b + c) = a b + a
// c, q b + r = a with |r| < |b| and r's sign a's, s^2 <= a < (s + 1)^2, g | a, g | b, gcd(a / g, b / g) = 1), aliasing
// (r = a op a, r = a op r), the operators' block reuse (the allocation counters: rvalue chains and compound assignment
// with room take no block), the procedural forms' domain statuses (b = 0, sqrt of a negative: untouched targets), the
// scratch (with no scope a product above the S tier takes heap scratch of its quote, inside a scope none), and the one-level
// proxy (contract 08 v5: c = a op b into c's room, nested, aliased).
#include "cxx/integer.hpp"
#include "support/gate.hpp"
#include <string>
#include <vector>

namespace {

using sbn4::Integer;
using sbn4::cxx::limb;
gate::rng R(0x1e7e9e5);
uint64_t cases = 0;

Integer rand_int(size_t n, bool allow_neg = true) {
    std::vector<limb> d(n ? n : 1);
    for (size_t i = 0; i < n; ++i) d[i] = R();
    if (n && R() % 4 == 0) d[n - 1] &= 0xff;            // short top limbs
    if (n > 2 && R() % 4 == 0) d[0] = 0, d[1] = 0;      // zero low limbs
    return Integer::from_limbs(d.data(), n, allow_neg && (R() & 1));
}
__int128 val(const Integer &x) {
    __int128 v = 0;
    for (size_t i = x.size(); i-- > 0;) v = (v << 64) | x.limbs()[i];
    return x.negative() ? -v : v;
}

void small_cases() {
    for (int i = 0; i < 20000; ++i) {
        const int64_t s = (R() & 1) ? int64_t(R() % 2000) - 1000 : int64_t(R() >> 2) * ((R() & 1) ? 1 : -1);
        const int64_t t = (R() & 1) ? int64_t(R() % 2000) - 1000 : int64_t(R() >> 3) * ((R() & 1) ? 1 : -1);
        const Integer a(s), b(t);
        CHECK(val(a) == s && a.fits_int64() && a.to_int64() == s);
        CHECK(val(a + b) == __int128(s) + t && val(a - b) == __int128(s) - t && val(a * b) == __int128(s) * t);
        CHECK(sbn4::cxx::cmp(a, b) == (s < t ? -1 : s > t ? 1 : 0) && (a == b) == (s == t));
        if (t) {
            CHECK(val(a / b) == s / t && val(a % b) == s % t);
            Integer q, r;
            CHECK(sbn4::cxx::divrem(q, r, a, b).ok() && val(q) == s / t && val(r) == s % t);
        }
        if (s >= 0) {
            Integer r;
            CHECK(sbn4::cxx::sqrt(r, a).ok());
            const __int128 v = val(r);
            CHECK(v * v <= s && (v + 1) * (v + 1) > s);
        }
        Integer g;
        sbn4::cxx::gcd(g, a, b);
        __int128 x = s < 0 ? -__int128(s) : s, y = t < 0 ? -__int128(t) : t;
        while (y) x %= y, std::swap(x, y);
        CHECK(val(g) == x);
        CHECK(val(-a) == -__int128(s) && val(sbn4::cxx::abs(a)) == (s < 0 ? -__int128(s) : s));
        ++cases;
    }
    CHECK(Integer(int64_t(INT64_MIN)).to_int64() == INT64_MIN && Integer(int64_t(INT64_MIN)).fits_int64());
    CHECK(!(Integer(uint64_t(1) << 63)).fits_int64() && Integer(~uint64_t(0)).size() == 1);
}

// the two-limb fast paths (a target with room) against the general ones (a target of exactly the need, no room for the
// fast path): every pair of edge magnitudes and signs, every operation, aliased and not
void edge_cases() {
    const limb M = ~limb(0);
    const limb mags[][2] = {{0, 0}, {1, 0}, {limb(1) << 63, 0}, {M, 0}, {0, 1}, {0, limb(1) << 63}, {M, M}, {1, M}, {M, 1}};
    std::vector<Integer> v;
    for (auto &m : mags)
        for (bool n : {false, true}) v.push_back(Integer::from_limbs(m, 2, n));
    for (const Integer &a : v)
        for (const Integer &b : v) {
            for (int op = 0; op < 3; ++op) {
                Integer roomy = rand_int(12), exact;   // (exact: the shared zero -> a new block of the need)
                auto run = [&](Integer &r) {
                    if (op == 0) sbn4::cxx::add(r, a, b);
                    else if (op == 1) sbn4::cxx::sub(r, a, b);
                    else sbn4::cxx::mul(r, a, b);
                };
                run(roomy), run(exact);
                CHECK_MSG(roomy == exact, "fast path op %d", op);
                Integer al = a;
                Integer big = rand_int(12);
                big = a;   // (room)
                if (op == 0) sbn4::cxx::add(big, big, b);
                else if (op == 1) sbn4::cxx::sub(big, big, b);
                else sbn4::cxx::mul(big, big, b);
                CHECK(big == exact);
                (void)al;
            }
            ++cases;
        }
}

// text: int64 values against std::to_string, random values round trip in every base class, signs, leading zeros, the
// statuses of bad input (r untouched)
void text_cases() {
    for (int i = 0; i < 2000; ++i) {
        const int64_t v = (R() & 1) ? int64_t(R()) : int64_t(R() % 1000) - 500;
        const Integer x(v);
        CHECK(sbn4::cxx::to_string(x) == std::to_string(v));
        Integer y;
        CHECK(sbn4::cxx::from_string(y, std::to_string(v)).ok() && y == x);
    }
    for (size_t n : {1, 2, 5, 40, 300, 3000})
        for (unsigned base : {2u, 3u, 10u, 16u, 36u, 37u, 64u}) {
            const Integer x = rand_int(n);
            const std::string t = sbn4::cxx::to_string(x, base);
            Integer y;
            CHECK_MSG(sbn4::cxx::from_string(y, t, base).ok() && y == x, "round trip base %u n %zu", base, n);
            ++cases;
        }
    Integer y(7);
    CHECK(sbn4::cxx::from_string(y, "000123").ok() && y == Integer(123));
    CHECK(sbn4::cxx::from_string(y, "+42").ok() && y == Integer(42) && sbn4::cxx::from_string(y, "-0").ok() && y.is_zero());
    CHECK(sbn4::cxx::from_string(y, "FF", 16).ok() && y == Integer(255) && sbn4::cxx::to_string(Integer(255), 16) == "ff");
    CHECK(sbn4::cxx::to_string(Integer()) == "0" && sbn4::cxx::to_string(Integer(-5), 2) == "-101");
    y = Integer(9);
    sbn4::status st = sbn4::cxx::from_string(y, "12x4");
    CHECK(st.about == sbn4::subject::domain && st.needed == 2 && y == Integer(9));
    CHECK(sbn4::cxx::from_string(y, "").about == sbn4::subject::domain && sbn4::cxx::from_string(y, "-").about == sbn4::subject::domain);
    CHECK(sbn4::cxx::from_string(y, "19", 9).about == sbn4::subject::domain && y == Integer(9));
    ++cases;
}

void big_cases(bool scoped) {
    const size_t sizes[] = {0, 1, 2, 3, 5, 8, 17, 40, 100, 300, 1000, 3000};
    for (size_t na : sizes)
        for (size_t nb : sizes) {
            if (na * nb > 3000 * 300) continue;
            const Integer a = rand_int(na), b = rand_int(nb), c = rand_int(nb ? nb : 1);
            CHECK(a + b - b == a && a + b == b + a && a - a == Integer());
            CHECK(a * b == b * a && a * (b + c) == a * b + a * c);
            if (!b.is_zero()) {
                Integer q, r;
                CHECK(sbn4::cxx::divrem(q, r, a, b).ok());
                CHECK(q * b + r == a && sbn4::cxx::cmpabs(r, b) < 0 && (r.is_zero() || r.negative() == a.negative()));
                CHECK(q == a / b && r == a % b);
                CHECK((a * b) / b == a && (a * b) % b == Integer());
            }
            if (!a.negative()) {
                Integer s;
                CHECK(sbn4::cxx::sqrt(s, a).ok());
                CHECK(s * s <= a && (s + Integer(1)) * (s + Integer(1)) > a);
            }
            if (na <= 300 && nb <= 300) {
                Integer g;
                sbn4::cxx::gcd(g, a, b);
                if (!g.is_zero()) {
                    CHECK(a % g == Integer() && b % g == Integer());
                    Integer h;
                    sbn4::cxx::gcd(h, a / g, b / g);
                    CHECK(h == Integer(1));
                }
            }
            ++cases;
            (void)scoped;
        }
}

void aliasing() {
    for (size_t n : {1, 3, 20, 400}) {
        const Integer a0 = rand_int(n), b0 = rand_int(n + 1);
        Integer a = a0;
        sbn4::cxx::add(a, a, a);
        CHECK(a == a0 * Integer(2));
        a = a0;
        sbn4::cxx::sub(a, a, a);
        CHECK(a.is_zero());
        a = a0;
        sbn4::cxx::mul(a, a, a);
        CHECK(a == a0 * a0);
        Integer r = b0;
        sbn4::cxx::sub(r, a0, r);
        CHECK(r == a0 - b0);
        r = b0;
        sbn4::cxx::mul(r, a0, r);
        CHECK(r == a0 * b0);
        // a target with room that is also an operand: the product must not be written over its operand
        Integer big = rand_int(4 * n + 8);
        big = b0;   // (keeps its 4 n + 8 limbs of room)
        CHECK(big.capacity() >= 2 * n + 1);
        sbn4::cxx::mul(big, a0, big);
        CHECK(big == a0 * b0);
        Integer big2 = rand_int(4 * n + 8);
        big2 = a0;
        sbn4::cxx::sqr(big2, big2);
        CHECK(big2 == a0 * a0);
        Integer big3 = rand_int(4 * n + 8, false);
        big3 = sbn4::cxx::abs(a0) * sbn4::cxx::abs(a0) + Integer(3);
        const Integer sq_in = big3;
        CHECK(sbn4::cxx::sqrt(big3, big3).ok() && big3 == sbn4::cxx::abs(a0));
        (void)sq_in;
        Integer q = a0 * b0 + Integer(5), rr = b0;
        CHECK(sbn4::cxx::divrem(q, rr, q, rr).ok() && q * b0 + rr == a0 * b0 + Integer(5));
        ++cases;
    }
}

void reuse_and_status() {
#if SBN4_CHECKED
    auto &cnt = sbn4::cxx::counters();
    uint64_t before = 0;
#endif
    const Integer a = rand_int(10), b = rand_int(10), c = rand_int(10);
    // an rvalue chain: one block for a + b (11 limbs), then reused by the rest (|... + c| fits 12 limbs? no: 11 + 1)
#if SBN4_CHECKED
    before = cnt.blocks.load();
#endif
    Integer t = a + b;
#if SBN4_CHECKED
    const uint64_t first = cnt.blocks.load() - before;
    before = cnt.blocks.load();
#endif
    Integer u = std::move(t) - c;   // (t's block: 11 limbs hold |a + b - c| <= 11 + ... : at most 12 -> maybe new)
#if SBN4_CHECKED
    CHECK(first == 1 && cnt.blocks.load() - before <= 1);
#endif
    // compound assignment with room: none
    Integer acc = Integer::from_limbs(std::vector<limb>(64, 0).data(), 0, false);
    acc = rand_int(40, false);
#if SBN4_CHECKED
    before = cnt.blocks.load();
#endif
    for (int i = 0; i < 100; ++i) acc -= Integer(1);   // (a 40-limb value minus 1: its block holds every result)
#if SBN4_CHECKED
    CHECK(cnt.blocks.load() - before == 100);       // (Integer(1) itself takes a block each time: 100; the subtraction none)
    // move and default construction take none
    before = cnt.blocks.load();
#endif
    Integer m = std::move(acc), z;
#if SBN4_CHECKED
    CHECK(cnt.blocks.load() == before);
#endif
    CHECK(acc.is_zero() && z.is_zero());
    // domain statuses: the targets untouched
    Integer q(7), r(9), s(11);
    const sbn4::status st = sbn4::cxx::divrem(q, r, a, Integer());
    CHECK(st.c == sbn4::code::unsupported && st.about == sbn4::subject::domain && q == Integer(7) && r == Integer(9));
    CHECK(sbn4::cxx::sqrt(s, Integer(-4)).about == sbn4::subject::domain && s == Integer(11));
    (void)u;
    (void)m;
    ++cases;
}

void scratch() {
#if SBN4_CHECKED
    auto &cnt = sbn4::cxx::counters();
    uint64_t before = cnt.scratch.load();
#endif
    const Integer a = rand_int(3000, false), b = rand_int(3000, false);
    const Integer p = a * b;   // (above the S tier: a frame)
#if SBN4_CHECKED
    CHECK(cnt.scratch.load() - before == 1);
#endif
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 28;
    CHECK(reg.create(o).ok());
    {
        sbn4::cxx::scope sc(reg);
#if SBN4_CHECKED
        before = cnt.scratch.load();
#endif
        const Integer p2 = a * b;
#if SBN4_CHECKED
        CHECK(cnt.scratch.load() == before);
#endif
        CHECK(p2 == p);
        big_cases(true);
    }
    ++cases;
}

// the one-level proxy (contract 08 v5): c = a op b into c's room without a block, a construction one block, nested
// expressions, comparisons of expressions, aliasing through the proxy (a = a op b)
void proxies() {
#if SBN4_CHECKED
    auto &cnt = sbn4::cxx::counters();
    uint64_t before = 0;
#endif
    const Integer a = rand_int(6), b = rand_int(4) + Integer(3), c0 = rand_int(5);
    Integer c = rand_int(20);   // (20 limbs of room)
#if SBN4_CHECKED
    before = cnt.blocks.load();
#endif
    c = a + b;
    c = a - b;
    c = a * b;
    c = a / b;
#if SBN4_CHECKED
    CHECK(cnt.blocks.load() == before);
#endif
    Integer s, d, p, q, r;
    sbn4::cxx::add(s, a, b), sbn4::cxx::sub(d, a, b), sbn4::cxx::mul(p, a, b);
    CHECK(sbn4::cxx::divrem(q, r, a, b).ok());
    c = a % b;
    CHECK(c == r);
#if SBN4_CHECKED
    before = cnt.blocks.load();
#endif
    const Integer x = a * b;
#if SBN4_CHECKED
    CHECK(cnt.blocks.load() == before + 1);
#endif
    CHECK(x == p);
    CHECK((a + b) * c0 == s * c0 && a + b + c0 == s + c0 && -(a - b) == -d && a * b == b * a && a + b != a - b);
    CHECK((a + b) / b == s / b && (a * b) % b == Integer());
    Integer y = a;
    y = y + b;
    CHECK(y == s);
    y = a;
    y = b - y;
    CHECK(y == -d);
    y = a;
    y = y * y;
    CHECK(y == a * a);
    y = a;
    y = y / b;
    CHECK(y == q);
    y = a;
    y = y % b;
    CHECK(y == r);
    y = a;
    y += y;
    CHECK(y == a + a);
    ++cases;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    small_cases();
    edge_cases();
    text_cases();
    big_cases(false);
    aliasing();
    reuse_and_status();
    scratch();
    proxies();
    std::printf("cxx_integer_gate: %llu cases, %.2f s\n", (unsigned long long)cases, gate::seconds() - t0);
    return gate::finish("cxx_integer_gate");
}
