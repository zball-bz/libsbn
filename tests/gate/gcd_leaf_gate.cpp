// SPDX-License-Identifier: LGPL-3.0-or-later
// The GCD's word kernels (docs/design/gcd.md step 1): the head matrix (determinant 1, nonnegative reduced heads, the
// observer's quotients rebuild it), the rows (every split against the scalar reference, carries through runs of zero
// and all-ones limbs, the u52 rows with entries above 2^52), the word and two-word GCDs, the small GCD and Jacobi symbol
// against the binary references of tests/support/oracle (random, unbalanced, common powers of two, multiples, equal,
// near-equal, Fibonacci pairs, one- and two-limb operands, declared top zeros), the work quote (guard limbs), inputs
// preserved, only the gcd's limbs written.
#include "core/gcd/rows.hpp"
#include "core/gcd/small.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <functional>
#include <vector>

using namespace sbn4::core::gcd;
using limb = uint64_t;
using u128 = unsigned __int128;

static gate::rng R(0x9cd1eaf5ull);
static constexpr limb canary = 0x5a5a5a5a5a5a5a5aull;

// Random limbs with runs of zero and all-ones limbs (carry chains) in about a quarter of the calls.
static void fill(limb *x, size_t n) {
    const unsigned mode = unsigned(R.below(4));
    for (size_t i = 0; i < n; ++i) {
        const limb r = R();
        x[i] = mode == 0 ? (r & 1 ? ~limb(0) : 0) : mode == 1 && (r & 7) < 3 ? (r & 8 ? ~limb(0) : 0) : r;
    }
}

static size_t norm(const limb *a, size_t n) {
    while (n && !a[n - 1])
        --n;
    return n;
}

// ---- head matrix ----

struct record {
    std::vector<std::pair<unsigned, limb>> q;
    void operator()(unsigned d, limb v) { q.push_back({d, v}); }
};

// x u - y v for 2-limb x, y and word u, v: as a 3-limb two's complement value; returns false when negative.
static bool combo(const limb *x, limb u, const limb *y, limb v, limb *out) {
    limb p[3], s[3];
    p[2] = oracle::mul_1(p, x, 2, u, 0, false);
    s[2] = oracle::mul_1(s, y, 2, v, 0, false);
    return !oracle::sub_n(out, p, s, 3, 0);
}

static void head_checks() {
    unsigned taken = 0;
    for (unsigned t = 0; t < 20000; ++t) {
        limb a[2] = {R(), R()}, b[2] = {R(), R()};
        if (t % 3 == 1)
            b[1] = a[1] - R.below(1u << 20);   // near-equal heads
        if (t % 3 == 2)
            b[1] = a[1] >> R.below(40);        // a large first quotient
        const unsigned sh = unsigned(__builtin_clzll(a[1] | b[1] | 1));
        a[1] = (a[1] << sh) | (sh ? a[0] >> (64 - sh) : 0);
        b[1] = (b[1] << sh) | (sh ? b[0] >> (64 - sh) : 0);
        a[0] <<= sh;
        b[0] <<= sh;
        word_matrix m;
        record rec;
        const bool got = t & 1 ? head_matrix<33>(a[1], a[0], b[1], b[0], &m, std::ref(rec))
                               : head_matrix<44>(a[1], a[0], b[1], b[0], &m, std::ref(rec));
        if (!got)
            continue;
        ++taken;
        const u128 det = u128(m.u[0][0]) * m.u[1][1] - u128(m.u[0][1]) * m.u[1][0];
        CHECK(det == 1);
        CHECK(!((m.u[0][0] | m.u[0][1] | m.u[1][0] | m.u[1][1]) >> 63));
        limb alpha[3], beta[3];
        CHECK(combo(a, m.u[1][1], b, m.u[0][1], alpha));
        CHECK(combo(b, m.u[0][0], a, m.u[1][0], beta));
        limb w[2][2] = {{1, 0}, {0, 1}};
        for (auto [d, q] : rec.q) {
            if (d) {
                w[0][1] += q * w[0][0];
                w[1][1] += q * w[1][0];
            } else {
                w[0][0] += q * w[0][1];
                w[1][0] += q * w[1][1];
            }
        }
        CHECK(w[0][0] == m.u[0][0] && w[0][1] == m.u[0][1] && w[1][0] == m.u[1][0] && w[1][1] == m.u[1][1]);
    }
    CHECK(taken > 10000);
}

// A matrix of determinant 1 from a random quotient sequence, entries below 2^bits.
static word_matrix random_matrix(unsigned bits) {
    limb w[2][2] = {{1, 0}, {0, 1}};
    for (unsigned k = 0; k < 200; ++k) {
        const unsigned d = unsigned(R.below(2));
        const limb q = 1 + R.below(k % 5 == 0 ? 1u << 20 : 4);
        limb n[2][2] = {{w[0][0], w[0][1]}, {w[1][0], w[1][1]}};
        if (d) {
            n[0][1] += q * w[0][0];
            n[1][1] += q * w[1][0];
        } else {
            n[0][0] += q * w[0][1];
            n[1][0] += q * w[1][1];
        }
        const u128 big = std::max({u128(w[0][0]) + u128(q) * w[0][1], u128(w[0][1]) + u128(q) * w[0][0],
                                   u128(w[1][0]) + u128(q) * w[1][1], u128(w[1][1]) + u128(q) * w[1][0]});
        if (big >> bits)
            break;
        std::copy(&n[0][0], &n[0][0] + 4, &w[0][0]);
    }
    return {{{w[0][0], w[0][1]}, {w[1][0], w[1][1]}}};
}

static void rows_checks() {
    static constexpr size_t lengths[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 23, 24, 31, 47, 48, 49, 63, 64, 65, 100, 159,
                                         160, 161, 333};
    for (size_t n : lengths)
        for (unsigned t = 0; t < 24; ++t) {
            const word_matrix m = random_matrix(t % 3 == 0 ? 62 : t % 3 == 1 ? 33 : 52);
            std::vector<limb> al(n + 1, 0), be(n + 1, 0), a(n + 1), b(n + 1), tmp(n + 1);
            fill(al.data(), n);
            fill(be.data(), n);
            // (a, b) = M (alpha, beta), the reference.
            a[n] = oracle::mul_1(a.data(), al.data(), n, m.u[0][0], 0, false);
            tmp[n] = oracle::mul_1(tmp.data(), be.data(), n, m.u[0][1], 0, false);
            CHECK(!oracle::add_n(a.data(), a.data(), tmp.data(), n + 1, 0));
            b[n] = oracle::mul_1(b.data(), al.data(), n, m.u[1][0], 0, false);
            tmp[n] = oracle::mul_1(tmp.data(), be.data(), n, m.u[1][1], 0, false);
            CHECK(!oracle::add_n(b.data(), b.data(), tmp.data(), n + 1, 0));
            for (row_split s : {row_split::scalar, row_split::ifma52, row_split::half32}) {
                std::vector<limb> x = a, y = b;
                const size_t r = rows_reduce(x.data(), y.data(), n + 1, m, s);
                CHECK(x == al && y == be);
                CHECK(r == (al[n] | be[n] ? n + 1 : n));
                // compose: (alpha, beta) times M from the right = (u00 al + u10 be, u01 al + u11 be).
                std::vector<limb> cx = al, cy = be, rx(n + 1), ry(n + 1);
                rows_compose(cx.data(), cy.data(), n + 1, m, s);
                rx[n] = oracle::mul_1(rx.data(), al.data(), n, m.u[0][0], 0, false);
                tmp[n] = oracle::mul_1(tmp.data(), be.data(), n, m.u[1][0], 0, false);
                oracle::add_n(rx.data(), rx.data(), tmp.data(), n + 1, 0);
                ry[n] = oracle::mul_1(ry.data(), al.data(), n, m.u[0][1], 0, false);
                tmp[n] = oracle::mul_1(tmp.data(), be.data(), n, m.u[1][1], 0, false);
                oracle::add_n(ry.data(), ry.data(), tmp.data(), n + 1, 0);
                CHECK(cx == rx && cy == ry);
            }
            // The u52 rows: digits below 2^52, entries up to 2^62 (above 2^52: the exact scalar pass).
            const limb mask = (limb(1) << 52) - 1;
            std::vector<limb> dal(n + 2, 0), dbe(n + 2, 0), da(n + 2, 0), db(n + 2, 0);
            for (size_t j = 0; j < n; ++j) {
                dal[j] = al[j] & mask;
                dbe[j] = be[j] & mask;
            }
            u128 ca = 0, cb = 0;
            for (size_t j = 0; j < n + 2; ++j) {
                const u128 x = u128(m.u[0][0]) * dal[j] + u128(m.u[0][1]) * dbe[j] + ca;
                const u128 y = u128(m.u[1][0]) * dal[j] + u128(m.u[1][1]) * dbe[j] + cb;
                da[j] = limb(x) & mask;
                db[j] = limb(y) & mask;
                ca = x >> 52;
                cb = y >> 52;
            }
            CHECK(!ca && !cb);
            size_t r = n + 2;
            while (r && !(da[r - 1] | db[r - 1]))
                --r;
            const size_t got = rows_reduce52(da.data(), db.data(), r, m);
            CHECK(got == std::max(norm(dal.data(), n), norm(dbe.data(), n)));
            CHECK(std::equal(da.begin(), da.begin() + long(r), dal.begin()) &&
                  std::equal(db.begin(), db.begin() + long(r), dbe.begin()));
        }
}

static void stripe_stitch_checks() {
    using I = __int128;
    // Build a bank of diverse valid Lehmer word_matrices (both head_matrix<33> and extreme 63-bit random matrices).
    static constexpr unsigned BANK = 128;
    std::vector<word_matrix> bank(BANK);
    for (unsigned i = 0; i < BANK; ++i) {
        if (i % 4 == 0) {
            bank[i] = random_matrix(62);
        } else {
            for (;;) {
                limb a[2] = {R(), R()}, b[2] = {R(), R()};
                if (i % 4 == 1) b[1] = a[1] - R.below(1u << 16);
                if (i % 4 == 2) b[1] = a[1] >> R.below(30);
                const unsigned sh = unsigned(__builtin_clzll(a[1] | b[1] | 1));
                a[1] = (a[1] << sh) | (sh ? a[0] >> (64 - sh) : 0);
                b[1] = (b[1] << sh) | (sh ? b[0] >> (64 - sh) : 0);
                a[0] <<= sh;
                b[0] <<= sh;
                if (head_matrix<33>(a[1], a[0], b[1], b[0], &bank[i])) break;
            }
        }
    }
    static constexpr size_t lengths[] = {48, 64, 96, 128, 192, 48, 64, 96, 128, 256, 384, 448};
    const size_t max_n = 448;
    std::vector<limb> al(max_n), be(max_n), ref_a(max_n), ref_b(max_n), st_a(max_n), st_b(max_n);
    const unsigned n_cases = gate::tsan ? 10000u : 100000u;
    for (unsigned tc = 0; tc < n_cases; ++tc) {
        const size_t n = lengths[tc % (sizeof(lengths) / sizeof(lengths[0]))];
        const unsigned P = 2u + (tc % 3u);
        const unsigned t = 1u + (tc % 12u);
        word_matrix Hs[12];
        for (unsigned r = 0; r < t; ++r) Hs[r] = bank[(tc * 7u + r * 13u) & (BANK - 1u)];
        // Construct nonnegative inputs guaranteed not to wrap when composed/reduced across t <= 12 steps:
        // leave 13 guard limbs at top so rows_compose over 12 steps fits strictly in n limbs.
        const size_t base = n - 13;
        fill(al.data(), base);
        fill(be.data(), base);
        std::fill(al.begin() + long(base), al.begin() + long(n), 0);
        std::fill(be.begin() + long(base), be.begin() + long(n), 0);
        if (tc % 8 == 0) {
            const limb pat = (tc & 8) ? ~limb(0) : (limb(1) << 63);
            for (size_t j = 0; j < base; ++j) {
                al[j] = (j & 1) ? pat : (R() & 1 ? 0 : ~limb(0));
                be[j] = (j & 1) ? 0 : (pat - 1);
            }
        }
        std::copy(al.begin(), al.begin() + long(n), ref_a.begin());
        std::copy(be.begin(), be.begin() + long(n), ref_b.begin());
        for (unsigned r = t; r-- > 0;) {
            const word_matrix HT = {{{Hs[r].u[0][0], Hs[r].u[1][0]}, {Hs[r].u[0][1], Hs[r].u[1][1]}}};
            rows_compose(ref_a.data(), ref_b.data(), n, HT, row_split::half32);
        }
        std::copy(ref_a.begin(), ref_a.begin() + long(n), st_a.begin());
        std::copy(ref_b.begin(), ref_b.begin() + long(n), st_b.begin());

        size_t rn = n;
        for (unsigned r = 0; r < t && rn; ++r) rn = rows_reduce(ref_a.data(), ref_b.data(), rn, Hs[r], row_split::scalar);

        size_t lo[4]{}, hi[4]{};
        const size_t chunk = ((n / P) + 7) & ~size_t(7);
        for (unsigned i = 0; i < P; ++i) {
            lo[i] = std::min(n, size_t(i) * chunk);
            hi[i] = (i + 1 == P) ? n : std::min(n, size_t(i + 1) * chunk);
        }
        limb ea[4][13]{}, eb[4][13]{};
        for (unsigned i = 0; i < P; ++i) {
            if (lo[i] >= hi[i]) continue;
            for (unsigned r = 0; r < t; ++r) {
                int64_t ca = 0, cb = 0;
                rows_reduce_stripe(st_a.data() + lo[i], st_b.data() + lo[i], hi[i] - lo[i], Hs[r], ca, cb);
                const I s00 = I(Hs[r].u[0][0]), s01 = I(Hs[r].u[0][1]), s10 = I(Hs[r].u[1][0]), s11 = I(Hs[r].u[1][1]);
                I va = I(ca), vb = I(cb);
                for (unsigned j = 0; j < 13; ++j) {
                    const I x = j < 12 ? I(ea[i][j]) : I(int64_t(ea[i][12]));
                    const I y = j < 12 ? I(eb[i][j]) : I(int64_t(eb[i][12]));
                    const I na = x * s11 - y * s01 + va, nb = y * s00 - x * s10 + vb;
                    ea[i][j] = limb(na), eb[i][j] = limb(nb);
                    va = na >> 64, vb = nb >> 64;
                }
            }
        }
        limb top_ea[13]{}, top_eb[13]{};
        auto add_top_vec = [](limb top[13], const limb e[13]) {
            (void)oracle::add_n(top, top, e, 13, 0);
        };
        auto add_top_s64 = [&](limb top[13], int64_t v) {
            if (!v) return;
            limb ext[13];
            ext[0] = limb(v);
            std::fill(ext + 1, ext + 13, v < 0 ? ~limb(0) : limb(0));
            add_top_vec(top, ext);
        };
        for (unsigned i = 0; i < P; ++i) {
            if (lo[i] >= hi[i]) continue;
            if (hi[i] == n) {
                add_top_vec(top_ea, ea[i]);
                add_top_vec(top_eb, eb[i]);
                continue;
            }
            auto stitch_one = [&](limb *dst, const limb e[13]) -> int64_t {
                if (int64_t(e[12]) >= 0) {
                    unsigned el = 13;
                    while (el && !e[el - 1]) --el;
                    if (!el) return 0;
                    const size_t cnt = std::min<size_t>(el, n - hi[i]);
                    limb cy = oracle::add_n(dst + hi[i], dst + hi[i], e, cnt, 0);
                    for (size_t k = hi[i] + cnt; k < n && cy; ++k) {
                        const limb v = dst[k] + cy;
                        cy = v < cy;
                        dst[k] = v;
                    }
                    return int64_t(cy);
                }
                limb mag[13], c = 1;
                for (unsigned j = 0; j < 13; ++j) {
                    const limb v = ~e[j] + c;
                    c = v < c;
                    mag[j] = v;
                }
                unsigned el = 13;
                while (el && !mag[el - 1]) --el;
                if (!el) return 0;
                const size_t cnt = std::min<size_t>(el, n - hi[i]);
                limb bw = oracle::sub_n(dst + hi[i], dst + hi[i], mag, cnt, 0);
                for (size_t k = hi[i] + cnt; k < n && bw; ++k) {
                    const limb v = dst[k];
                    dst[k] = v - bw;
                    bw = v < bw;
                }
                return -int64_t(bw);
            };
            add_top_s64(top_ea, stitch_one(st_a.data(), ea[i]));
            add_top_s64(top_eb, stitch_one(st_b.data(), eb[i]));
        }
        bool top_zero = true;
        for (unsigned j = 0; j < 13; ++j)
            if (top_ea[j] | top_eb[j]) top_zero = false;
        CHECK(top_zero);
        CHECK(std::equal(st_a.begin(), st_a.begin() + long(n), ref_a.begin()) &&
              std::equal(st_b.begin(), st_b.begin() + long(n), ref_b.begin()));
    }
}

// ---- word and two-word ----

static void word_checks() {
    for (unsigned t = 0; t < 20000; ++t) {
        limb a = R() >> R.below(64), b = R() >> R.below(64);
        if (t % 4 == 0) {
            const limb g = R() >> R.below(64);
            a = (a >> 32) * (g >> 32);
            b = (b >> 40) * (g >> 32);
        }
        limb ref[2];
        size_t rn = oracle::gcd(ref, &a, 1, &b, 1);
        CHECK(gcd_1(a, b) == (rn ? ref[0] : 0));
        const limb a2[2] = {R(), R() >> R.below(64)}, b2[2] = {R(), t % 3 ? R() >> R.below(64) : a2[1]};
        rn = oracle::gcd(ref, a2, 2, b2, 2);
        const u128 g2 = gcd_2(u128(a2[0]) | u128(a2[1]) << 64, u128(b2[0]) | u128(b2[1]) << 64);
        CHECK(limb(g2) == (rn ? ref[0] : 0) && limb(g2 >> 64) == (rn > 1 ? ref[1] : 0));
        const limb n1 = R() | 1, n2[2] = {R() | 1, R() >> R.below(64)};
        CHECK(jacobi_word(a, n1) == oracle::jacobi(&a, 1, &n1, 1));
        CHECK(jacobi_2(u128(a2[0]) | u128(a2[1]) << 64, u128(n2[0]) | u128(n2[1]) << 64) ==
              oracle::jacobi(a2, 2, n2, 2));
    }
}

// ---- small GCD and Jacobi ----

struct operands {
    std::vector<limb> a, b;
};

// Shapes by kind, of about n and m limbs.
static operands make(unsigned kind, size_t n, size_t m) {
    operands o{std::vector<limb>(n), std::vector<limb>(m)};
    fill(o.a.data(), n);
    fill(o.b.data(), m);
    switch (kind) {
    case 1: {   // a common factor g of k limbs: a = g x, b = g y
        const size_t k = 1 + R.below(std::min(n, m));
        std::vector<limb> g(k), x(std::max<size_t>(n - k, 1)), y(std::max<size_t>(m - k, 1));
        fill(g.data(), k);
        g[k - 1] |= 1;
        fill(x.data(), x.size());
        fill(y.data(), y.size());
        std::vector<limb> p(x.size() + k), q(y.size() + k);
        oracle::mul(p.data(), x.data(), x.size(), g.data(), k);
        oracle::mul(q.data(), y.data(), y.size(), g.data(), k);
        std::copy(p.begin(), p.begin() + long(n), o.a.begin());
        std::copy(q.begin(), q.begin() + long(m), o.b.begin());
        break;
    }
    case 2: {   // a common power of two
        const size_t z = R.below(64 * std::min(n, m));
        for (auto *v : {&o.a, &o.b}) {
            std::vector<limb> s(v->size(), 0);
            for (size_t i = 0; i < v->size(); ++i) {
                const size_t j = i + z / 64;
                if (j < s.size())
                    s[j] |= (*v)[i] << (z % 64);
                if (z % 64 && j + 1 < s.size())
                    s[j + 1] |= (*v)[i] >> (64 - z % 64);
            }
            *v = s;
        }
        break;
    }
    case 3:   // equal
        o.b = o.a;
        break;
    case 4: {   // b = a + small
        o.b = o.a;
        limb c = 1 + R.below(1000);
        for (size_t i = 0; i < n && c; ++i) {
            o.b[i] += c;
            c = o.b[i] < c;
        }
        break;
    }
    case 5: {   // Fibonacci neighbours of about n limbs (the most Euclidean steps)
        std::vector<limb> f0(n + 1, 0), f1(n + 1, 0), t(n + 1);
        f1[0] = 1;
        while (norm(f1.data(), n + 1) < n) {
            oracle::add_n(t.data(), f0.data(), f1.data(), n + 1, 0);
            f0 = f1;
            f1 = t;
        }
        o.a.assign(f1.begin(), f1.begin() + long(n));
        o.b.assign(f0.begin(), f0.begin() + long(n));
        break;
    }
    case 6:   // declared top zeros
        for (size_t i = n / 2; i < n; ++i)
            o.a[i] = 0;
        break;
    case 7:   // powers of two
        std::fill(o.a.begin(), o.a.end(), 0);
        std::fill(o.b.begin(), o.b.end(), 0);
        o.a[R.below(n)] = limb(1) << R.below(64);
        o.b[R.below(m)] = limb(1) << R.below(64);
        break;
    }
    return o;
}

static void small_case(const operands &o) {
    const size_t an = o.a.size(), bn = o.b.size();
    const size_t work = small_work(an, bn);
    std::vector<limb> w(work + 8, canary), g(std::max(an, bn) + 2, canary), ref(std::max(an, bn) + 2);
    const std::vector<limb> a0 = o.a, b0 = o.b;
    const size_t gn = gate::watched([&] { return gcd_small(g.data(), o.a.data(), an, o.b.data(), bn, w.data()); }, "gcd_small");
    const size_t rn = oracle::gcd(ref.data(), o.a.data(), an, o.b.data(), bn);
    CHECK_MSG(gn == rn && std::equal(g.begin(), g.begin() + long(gn), ref.begin()), "gcd an %zu bn %zu", an, bn);
    CHECK(std::all_of(g.begin() + long(gn), g.end(), [](limb x) { return x == canary; }));
    CHECK(std::all_of(w.begin() + long(work), w.end(), [](limb x) { return x == canary; }));
    CHECK(o.a == a0 && o.b == b0);
    const size_t na = norm(o.a.data(), an), nb = norm(o.b.data(), bn);
    CHECK(gn <= (na && nb ? std::min(na, nb) : std::max(na, nb)));
    // The Jacobi symbol over an odd b (b's low bit forced) and an odd a.
    for (unsigned side = 0; side < 2; ++side) {
        std::vector<limb> x = side ? o.b : o.a, n = side ? o.a : o.b;
        if (n.empty())
            continue;
        n[0] |= 1;
        std::fill(w.begin(), w.end(), canary);
        const int j = gate::watched([&] { return jacobi(x.data(), x.size(), n.data(), n.size(), w.data()); }, "core jacobi");
        CHECK_MSG(j == oracle::jacobi(x.data(), x.size(), n.data(), n.size()), "jacobi %zu / %zu", x.size(),
                  n.size());
        CHECK(std::all_of(w.begin() + long(small_work(x.size(), n.size())), w.end(),
                          [](limb v) { return v == canary; }));
    }
}

static void small_checks(double &big_seconds) {
    static constexpr size_t sizes[] = {1, 2, 3, 4, 5, 8, 13, 31, 47, 48, 49, 64, 97, 128, 159, 160, 161, 200, 333, 512};
    // tsan (a gate without threads: the other variants keep every case): to 200 limbs and one 1024-limb case, the
    // binary reference's quadratic time (7.5 s of 5 with all of them).
    for (size_t n : sizes)
        for (unsigned kind = 0; kind < 8 && !(gate::tsan && n > 200); ++kind)
            for (unsigned t = 0; t < 3; ++t) {
                const size_t m = t == 0 ? n : t == 1 ? 1 + R.below(n) : std::min<size_t>(small_max, n + R.below(4));
                if (kind == 3 || kind == 4 || kind == 5) {
                    small_case(make(kind, n, n));
                    break;
                }
                small_case(make(kind, n, m));
            }
    // Long against one and two limbs (the odd-word residue in four chains from 32 limbs, the 3/2 remainder).
    for (size_t n : {3, 31, 32, 33, 100, 1024})
        for (size_t m : {1, 2})
            for (unsigned t = 0; t < 4; ++t)
                small_case(make(t & 1 ? 2 : 0, n, m));
    const double t0 = gate::seconds();
    for (unsigned kind : {0u, 1u, 5u})
        if (!gate::tsan || kind == 0) small_case(make(kind, small_max, kind == 1 ? small_max - 7 : small_max));
    big_seconds = gate::seconds() - t0;
}

int main() {
    const double t0 = gate::seconds();
    head_checks();
    const double t1 = gate::seconds();
    rows_checks();
    const double t1s = gate::seconds();
    stripe_stitch_checks();
    const double t2 = gate::seconds();
    word_checks();
    const double t3 = gate::seconds();
    double big = 0;
    small_checks(big);
    std::printf("gcd_leaf_gate: %.2f s (heads %.2f, rows %.2f, stripes %.2f, words %.2f, small %.2f of which the "
                "1024-limb cases %.2f, mostly the binary reference)\n",
                gate::seconds() - t0, t1 - t0, t1s - t1, t2 - t1s, t3 - t2, gate::seconds() - t3, big);
    return gate::finish("gcd_leaf_gate");
}
