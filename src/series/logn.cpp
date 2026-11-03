// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n)'s formula generator (series/logn.hpp).
#include "series/logn.hpp"
#include "nt/factor.hpp"
#include "series/catalog.hpp"
#include "series/gen/log_relations.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace sbn4::series {
namespace {

using i128 = __int128;
using u128 = unsigned __int128;

constexpr double cost_k = 18.0, zuniga_cost = 5.6;   // bench/runs/2026-11-03_logn_gen (gen_log_relations.py)
constexpr uint64_t x_end = uint64_t(1) << 32;       // x below 2^32

status unsupported() noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = log_n_max;
    return s;
}

// ---- relations ----

// a relation: the exponents of (x + 1) / (x - 1) (x = 0: of 2, log 2), primes ascending
constexpr unsigned rel_primes = 16;   // (x - 1)(x + 1) < 2^64: at most 15 distinct primes
struct relation {
    uint64_t x;
    double cost;
    unsigned np;
    uint32_t p[rel_primes];
    int8_t e[rel_primes];
};

// the primes to 97 and, for the odd ones, p^-1 mod 2^64 and floor((2^64 - 1) / p): m divisible by p exactly when
// m p^-1 <= that (Granlund and Montgomery), the quotient m p^-1
constexpr uint32_t small_p[25] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};
struct small_inverse {
    uint64_t inv, lim;
};
constexpr auto small_inv = [] {
    std::array<small_inverse, 25> t{};
    for (unsigned i = 1; i < 25; ++i) {
        uint64_t v = small_p[i];
        for (int k = 0; k < 6; ++k) v *= 2 - small_p[i] * v;
        t[i] = {v, ~uint64_t(0) / small_p[i]};
    }
    return t;
}();
// m >= 1 over the primes to 97: false if another prime divides it
bool smooth_exponents(uint64_t m, int (&e)[25]) noexcept {
    const unsigned z = unsigned(__builtin_ctzll(m));
    e[0] = int(z), m >>= z;
    for (unsigned i = 1; i < 25 && m > 1; ++i) {
        int k = 0;
        for (uint64_t q; (q = m * small_inv[i].inv) <= small_inv[i].lim;) m = q, ++k;
        e[i] = k;
    }
    return m == 1;
}

bool relation_of(uint64_t x, relation &r) noexcept {
    r = relation{};
    r.x = x, r.cost = log_relation_cost(x);
    if (x == 0) return r.np = 1, r.p[0] = 2, r.e[0] = 1, true;
    if (x < 2 || x >= x_end) return false;
    {   // the table's x are 97-smooth: divisions by the primes to 97 (no factor_word)
        int a[25] = {}, b[25] = {};
        if (smooth_exponents(x + 1, a) && smooth_exponents(x - 1, b)) {
            for (unsigned i = 0; i < 25; ++i)
                if (const int e = a[i] - b[i]) r.p[r.np] = small_p[i], r.e[r.np] = int8_t(e), ++r.np;
            return true;
        }
    }
    nt::word_factor a[nt::word_factor_max], b[nt::word_factor_max];
    const unsigned ka = nt::factor_word(x + 1, a), kb = nt::factor_word(x - 1, b);
    unsigned i = 0, j = 0;
    while (i < ka || j < kb) {
        uint64_t p;
        int e;
        if (j >= kb || (i < ka && a[i].p < b[j].p)) p = uint64_t(a[i].p), e = int(a[i].e), ++i;
        else if (i >= ka || b[j].p < a[i].p) p = uint64_t(b[j].p), e = -int(b[j].e), ++j;
        else p = uint64_t(a[i].p), e = int(a[i].e) - int(b[j].e), ++i, ++j;
        if (!e) continue;
        if (r.np == rel_primes) return false;
        r.p[r.np] = uint32_t(p), r.e[r.np] = int8_t(e), ++r.np;
    }
    return true;
}

// ---- the search's state: what is left of n's exponents on the primes above 7 ----

constexpr unsigned cand_max = 32, cache_max = 32, big_none = ~0u;   // a large prime's choices: all of them
constexpr unsigned pend_max = 40;
constexpr double large_ec = 2.2;   // a prime above 97 to take out (the table's ec run 1.9 .. 2.7)

// the index of p among the table's primes 11 .. 97, or big_none
unsigned big_index(uint32_t p) noexcept {
    for (unsigned i = 0; i < gen::log_big_count; ++i)
        if (gen::log_big_prime[i] == p) return i;
    return big_none;
}
double ec_of(uint32_t p) noexcept { return p <= 97 ? gen::log_big_ec[big_index(p)] : large_ec; }
int64_t gcd_i(int64_t a, int64_t b) noexcept {
    a = a < 0 ? -a : a, b = b < 0 ? -b : b;
    while (b) {
        const int64_t t = a % b;
        a = b, b = t;
    }
    return a;
}

// sparse rational coefficients on primes above 7, ascending; mask: the table's primes among them
struct pending {
    struct entry {
        uint32_t p;
        int64_t n, d;   // d > 0, lowest terms, n != 0
    };
    unsigned k = 0;
    entry e[pend_max];
    uint32_t mask = 0;
    uint32_t largest() const noexcept { return e[k - 1].p; }
    bool has(uint32_t p) const noexcept {
        for (unsigned i = 0; i < k; ++i)
            if (e[i].p == p) return true;
        return false;
    }
};
// out = t - (t_q / r_q) r on the primes above 7 (q = t's largest prime, in r); false when it does not fit
bool reduce(const pending &t, const relation &r, uint32_t q, pending &out) noexcept {
    out = pending{};
    int64_t rq = 0;
    for (unsigned k = 0; k < r.np; ++k)
        if (r.p[k] == q) rq = r.e[k];
    const pending::entry &tq = t.e[t.k - 1];
    if (!rq || tq.p != q) return false;
    // f = tq.n / (tq.d rq)
    int64_t fn = tq.n, fd = tq.d * rq;
    if (fd < 0) fn = -fn, fd = -fd;
    const int64_t g = gcd_i(fn, fd);
    fn /= g, fd /= g;
    unsigned i = 0, j = 0;
    auto put = [&](uint32_t p, int64_t n, int64_t d) {
        if (!n) return true;
        if (d < 0) n = -n, d = -d;
        const int64_t h = gcd_i(n, d);
        n /= h, d /= h;
        if (out.k == pend_max || n > (int64_t(1) << 40) || n < -(int64_t(1) << 40) || d > (int64_t(1) << 40))
            return false;
        out.e[out.k++] = {p, n, d};
        if (p <= 97) out.mask |= 1u << big_index(p);
        return true;
    };
    while (i < t.k - 1 || j < r.np) {   // t without q, minus f r (r's primes above 7 but q)
        while (j < r.np && (r.p[j] <= 7 || r.p[j] == q)) ++j;
        const bool ti = i < t.k - 1, rj = j < r.np;
        if (!ti && !rj) break;
        if (rj && (!ti || r.p[j] < t.e[i].p)) {
            if (!put(r.p[j], -fn * r.e[j], fd)) return false;
            ++j;
        } else if (ti && (!rj || t.e[i].p < r.p[j])) {
            out.e[out.k++] = t.e[i];
            if (t.e[i].p <= 97) out.mask |= 1u << big_index(t.e[i].p);
            ++i;
        } else {   // both: n/d - fn e / fd
            const pending::entry &a = t.e[i];
            if (!put(a.p, a.n * fd - fn * r.e[j] * a.d, a.d * fd)) return false;
            ++i, ++j;
        }
    }
    return true;
}

// ---- the choices for one prime ----

// the relations taking a prime above 97 out (q among their primes, every other prime below q): all of x = k q +- 1
// (k to 16) and 2 q^2 - 1 below 2^32 that qualify, by cost plus the ec of the primes they bring (all kept: a relation
// whose primes cancel with what is pending can look dear alone, 2000007 for 1000003)
struct prime_choices {
    uint32_t q;
    unsigned n;
    relation r[cand_max];
};

struct context {
    const uint64_t *excluded = nullptr;
    unsigned nex = 0;
    prime_choices cache[cache_max];
    unsigned ncache = 0;

    bool is_excluded(uint64_t x) const noexcept {
        for (unsigned i = 0; i < nex; ++i)
            if (excluded[i] == x) return true;
        return false;
    }
    void fill(uint32_t q, prime_choices &c) noexcept {
        c.q = q, c.n = 0;
        relation all[3 + 2 * 14];
        double est[3 + 2 * 14];
        unsigned na = 0;
        auto add = [&](uint64_t x) {
            if (x < 2 || x >= x_end || is_excluded(x)) return;
            relation &r = all[na];
            if (!relation_of(x, r)) return;
            bool has = false, smaller = true;
            double e = r.cost;
            for (unsigned k = 0; k < r.np; ++k)
                if (r.p[k] == q) has = true;
                else if (r.p[k] > q) smaller = false;
                else if (r.p[k] > 7) e += ec_of(r.p[k]);
            if (has && smaller) est[na++] = e;
        };
        const uint64_t Q = q;
        add(2 * Q - 1), add(2 * Q + 1);
        if (2 * Q * Q - 1 < x_end) add(2 * Q * Q - 1);
        for (uint64_t k = 3; k <= 16; ++k) add(k * Q - 1), add(k * Q + 1);
        unsigned order[3 + 2 * 14];
        for (unsigned i = 0; i < na; ++i) order[i] = i;
        std::sort(order, order + na, [&](unsigned a, unsigned b) { return est[a] < est[b] || (est[a] == est[b] && all[a].x < all[b].x); });
        c.n = std::min(na, cand_max);
        for (unsigned i = 0; i < c.n; ++i) c.r[i] = all[order[i]];
    }
    const prime_choices *of(uint32_t q) noexcept {
        for (unsigned i = 0; i < ncache; ++i)
            if (cache[i].q == q) return &cache[i];
        if (ncache == cache_max) return nullptr;
        fill(q, cache[ncache]);
        return &cache[ncache++];
    }
    // the least cost of a relation taking q out (the search's lower bound)
    double least(uint32_t q) noexcept {
        if (q <= 97) {   // the table's relations for q ascend by cost
            const unsigned i = big_index(q);
            for (uint32_t k = gen::log_rel_first[i]; k < gen::log_rel_first[i + 1]; ++k)
                if (!is_excluded(gen::log_rel[k].x)) return gen::log_rel[k].cost;
            return -1;
        }
        const prime_choices *c = of(q);
        if (!c || !c->n) return -1;
        double l = c->r[0].cost;
        for (unsigned i = 1; i < c->n; ++i) l = std::min(l, c->r[i].cost);
        return l;
    }
};

// ---- the search: the largest prime above 7 out first, by exact reduction ----

constexpr unsigned elim_max = constant_max_components - 4;   // room for a basis of 2, 3, 5, 7
// 2026-11-03, 600 random n (bench/runs/2026-11-03_logn_gen): the other pending primes counted at half their least
// cost and 10000 nodes found formulas within 0.8 % of the best of every variant on average (14 % worst); counted in
// full the search ends sooner but 2.8 % dearer, not at all (a true lower bound) needs 50000 nodes for 0.4 %
#ifndef SBN4_LOGN_BUDGET
#define SBN4_LOGN_BUDGET 10000
#define SBN4_LOGN_REST 0.5
#endif
constexpr unsigned node_budget = SBN4_LOGN_BUDGET;
constexpr double bound_rest = SBN4_LOGN_REST;

// a choice at a node: the relation's x and its estimate (its cost and the ec of what is left after it)
struct choice {
    uint64_t x;
    double est;
};
constexpr unsigned table_choices = 16;   // a table prime's: the best by cost plus the ec of the primes they bring

struct search {
    context &C;
    double base;   // the cheapest allowed basis of 2, 3, 5, 7
    double best;
    uint64_t cur[elim_max], chosen[elim_max];
    unsigned ncur, nchosen, nodes;

    void consider(const pending &t, uint32_t q, const relation &r, choice *out, unsigned &n) const noexcept {
        pending next;
        if (n == cand_max || !reduce(t, r, q, next)) return;
        double est = r.cost;
        for (unsigned i = 0; i < next.k; ++i) est += ec_of(next.e[i].p);
        out[n++] = {r.x, est};
    }
    // the choices for t's largest prime q, best estimate first
    unsigned choices(const pending &t, choice *out) noexcept {
        const uint32_t q = t.largest();
        unsigned n = 0;
        if (q <= 97) {
            // the table's relations for q by cost plus the ec of the primes they bring that are not pending: the best
            // table_choices of them, then reduced exactly
            const unsigned i = big_index(q);
            struct pick {
                uint32_t k;
                double est;
            } top[table_choices];
            unsigned nt = 0;
            for (uint32_t k = gen::log_rel_first[i]; k < gen::log_rel_first[i + 1]; ++k) {
                const gen::log_relation &g = gen::log_rel[k];
                if (C.is_excluded(g.x)) continue;
                double est = g.cost;
                for (uint32_t m = g.mask & ~t.mask; m; m &= m - 1) est += gen::log_big_ec[__builtin_ctz(m)];
                if (nt == table_choices && est >= top[nt - 1].est) continue;
                unsigned j = nt < table_choices ? nt++ : nt - 1;
                while (j > 0 && top[j - 1].est > est) top[j] = top[j - 1], --j;
                top[j] = {k, est};
            }
            for (unsigned j = 0; j < nt; ++j) {
                relation r;
                if (relation_of(gen::log_rel[top[j].k].x, r)) consider(t, q, r, out, n);
            }
        } else {
            const prime_choices *c = C.of(q);
            if (!c) return 0;
            for (unsigned j = 0; j < c->n; ++j) consider(t, q, c->r[j], out, n);
        }
        std::sort(out, out + n, [](const choice &a, const choice &b) { return a.est < b.est || (a.est == b.est && a.x < b.x); });
        return n;
    }

    void go(const pending &t, double cost) noexcept {
        if (++nodes > node_budget) return;
        if (!t.k) {
            if (cost + base < best) {
                best = cost + base, nchosen = ncur;
                std::copy(cur, cur + ncur, chosen);
            }
            return;
        }
        // a bound: one relation for the largest prime, and each other pending prime one of its own unless it
        // cancels (counted at bound_rest of its least cost: 1 a lower bound but for cancellations)
        double l = C.least(t.largest());
        if (l < 0) return;
        for (unsigned i = 0; i + 1 < t.k; ++i) {
            const double li = C.least(t.e[i].p);
            if (li < 0) return;
            l += bound_rest * li;
        }
        if (cost + base + l >= best || ncur == elim_max) return;
        choice ch[cand_max];
        const unsigned nc = choices(t, ch);
        for (unsigned i = 0; i < nc; ++i) {
            relation r;
            pending next;
            if (!relation_of(ch[i].x, r) || !reduce(t, r, t.largest(), next)) continue;
            cur[ncur++] = r.x;
            go(next, cost + r.cost);
            --ncur;
        }
    }
};

// ---- exact coefficients ----

struct ratio {
    i128 n, d;   // d > 0, lowest terms
};
u128 gcd_u(u128 a, u128 b) noexcept {
    while (b) {
        const u128 t = a % b;
        a = b, b = t;
    }
    return a;
}
u128 mag(i128 v) noexcept { return v < 0 ? u128(-v) : u128(v); }
constexpr u128 ratio_limit = u128(1) << 100;
bool make(i128 n, i128 d, ratio &r) noexcept {
    if (d < 0) n = -n, d = -d;
    const u128 g = gcd_u(mag(n), u128(d));
    if (g > 1) n /= i128(g), d /= i128(g);
    if (!n) d = 1;
    r = {n, d};
    return mag(n) < ratio_limit && u128(d) < ratio_limit;
}
bool div_r(const ratio &a, const ratio &b, ratio &out) noexcept {   // a / b, b nonzero
    const u128 g1 = gcd_u(mag(a.n), mag(b.n)), g2 = gcd_u(u128(a.d), u128(b.d));
    const i128 n1 = a.n / i128(g1), n2 = b.d / i128(g2), d1 = a.d / i128(g2), d2 = b.n / i128(g1);
    if (mag(n1) >> 62 || mag(n2) >> 62 || mag(d1) >> 62 || mag(d2) >> 62) return false;
    return make(n1 * n2, d1 * d2, out);
}
bool sub_mul(const ratio &a, const ratio &f, const ratio &b, ratio &out) noexcept {   // a - f b
    // (an fd bd - fn bn ad) / (ad fd bd), each factor below 2^100 is too wide: reduce step by step
    ratio fb;
    {
        const u128 g1 = gcd_u(mag(f.n), u128(b.d)), g2 = gcd_u(mag(b.n), u128(f.d));
        const i128 n1 = (f.n / i128(g1)), n2 = (b.n / i128(g2)), d1 = (f.d / i128(g2)), d2 = (b.d / i128(g1));
        if (mag(n1) >> 60 || mag(n2) >> 60 || u128(d1) >> 60 || u128(d2) >> 60) return false;
        if (!make(n1 * n2, d1 * d2, fb)) return false;
    }
    const u128 g = gcd_u(u128(a.d), u128(fb.d));
    const i128 la = fb.d / i128(g), lb = a.d / i128(g);
    if (mag(a.n) >> 62 || mag(fb.n) >> 62 || u128(la) >> 62 || u128(lb) >> 62 || u128(a.d) >> 62) return false;
    return make(a.n * la - fb.n * lb, a.d * la, out);
}

constexpr unsigned rows_max = 64, cols_max = constant_max_components + 1;

// coefficients c with sum_j c_j v(R_j) = t (t: n's exponents), the relations independent; false otherwise
bool solve(const uint32_t *tp, const int *te, unsigned tn, const relation *const *R, unsigned m, ratio *c) noexcept {
    uint32_t primes[rows_max];
    unsigned np = 0;
    auto add_prime = [&](uint32_t p) {
        for (unsigned i = 0; i < np; ++i)
            if (primes[i] == p) return true;
        if (np == rows_max) return false;
        primes[np++] = p;
        return true;
    };
    for (unsigned i = 0; i < tn; ++i)
        if (!add_prime(tp[i])) return false;
    for (unsigned j = 0; j < m; ++j)
        for (unsigned k = 0; k < R[j]->np; ++k)
            if (!add_prime(R[j]->p[k])) return false;
    ratio A[rows_max][cols_max];
    for (unsigned i = 0; i < np; ++i) {
        for (unsigned j = 0; j <= m; ++j) A[i][j] = {0, 1};
        for (unsigned j = 0; j < m; ++j)
            for (unsigned k = 0; k < R[j]->np; ++k)
                if (R[j]->p[k] == primes[i]) A[i][j] = {R[j]->e[k], 1};
        for (unsigned k = 0; k < tn; ++k)
            if (tp[k] == primes[i]) A[i][m] = {te[k], 1};
    }
    unsigned rank = 0;
    for (unsigned col = 0; col < m; ++col) {
        unsigned piv = rank;
        while (piv < np && !A[piv][col].n) ++piv;
        if (piv == np) return false;   // dependent
        for (unsigned j = 0; j <= m; ++j) std::swap(A[rank][j], A[piv][j]);
        const ratio p = A[rank][col];
        for (unsigned j = 0; j <= m; ++j)   // the pivot row over its pivot
            if (!div_r(A[rank][j], p, A[rank][j])) return false;
        for (unsigned i = 0; i < np; ++i) {
            if (i == rank || !A[i][col].n) continue;
            const ratio f = A[i][col];
            for (unsigned j = 0; j <= m; ++j)
                if (!sub_mul(A[i][j], f, A[rank][j], A[i][j])) return false;
        }
        ++rank;
    }
    for (unsigned i = rank; i < np; ++i)
        if (A[i][m].n) return false;   // t not in the span
    for (unsigned j = 0; j < m; ++j) c[j] = A[j][m];
    return true;
}

// ---- the basis: what the eliminating relations leave on 2, 3, 5, 7 ----

// rho = n's exponents minus sum_j f_j v(R_j) on 2, 3, 5, 7, with f_j what takes the then-largest prime above 7 out
// (R in the search's order), scaled to integers; false if it does not come out (overflow, or a prime above 7 left)
bool residual(const uint32_t *tp, const int *te, unsigned tn, const relation *R, unsigned m, int64_t (&rho)[4]) noexcept {
    pending t;
    ratio small[4] = {{0, 1}, {0, 1}, {0, 1}, {0, 1}};
    for (unsigned i = 0; i < tn; ++i)
        if (tp[i] > 7) {
            t.e[t.k++] = {tp[i], te[i], 1};
            if (tp[i] <= 97) t.mask |= 1u << big_index(tp[i]);
        } else {
            small[tp[i] == 2 ? 0 : tp[i] == 3 ? 1 : tp[i] == 5 ? 2 : 3] = {te[i], 1};
        }
    for (unsigned j = 0; j < m; ++j) {
        if (!t.k) return false;
        const uint32_t q = t.largest();
        int64_t rq = 0;
        for (unsigned k = 0; k < R[j].np; ++k)
            if (R[j].p[k] == q) rq = R[j].e[k];
        ratio f;
        if (!rq || !make(t.e[t.k - 1].n, i128(t.e[t.k - 1].d) * rq, f)) return false;
        for (unsigned k = 0; k < R[j].np; ++k)
            if (R[j].p[k] <= 7) {
                const unsigned i = R[j].p[k] == 2 ? 0 : R[j].p[k] == 3 ? 1 : R[j].p[k] == 5 ? 2 : 3;
                if (!sub_mul(small[i], f, ratio{R[j].e[k], 1}, small[i])) return false;
            }
        pending next;
        if (!reduce(t, R[j], q, next)) return false;
        t = next;
    }
    if (t.k) return false;
    u128 l = 1;
    for (const ratio &r : small) {
        l = l / gcd_u(l, u128(r.d)) * u128(r.d);
        if (l >> 40) return false;
    }
    for (unsigned i = 0; i < 4; ++i) {
        const i128 v = small[i].n * i128(l / u128(small[i].d));
        if (mag(v) >> 50) return false;
        rho[i] = int64_t(v);
    }
    return true;
}
// rho in the span of the base set's relations (independent on 2, 3, 5, 7): rank of [B | rho] = |B|, by fraction-free
// elimination on small integers
bool in_span(const gen::log_base_set &b, const int64_t (&rho)[4]) noexcept {
    i128 A[4][5];
    for (unsigned j = 0; j < b.n; ++j) {
        int e[25] = {}, f[25] = {};
        if (b.x[j] == 0) {
            e[0] = 1;
        } else if (!smooth_exponents(b.x[j] + 1, e) || !smooth_exponents(b.x[j] - 1, f)) {
            return false;
        }
        for (unsigned i = 0; i < 4; ++i) A[i][j] = e[i] - f[i];
    }
    for (unsigned i = 0; i < 4; ++i) A[i][b.n] = rho[i];
    unsigned rank = 0;
    for (unsigned c = 0; c <= b.n && rank < 4; ++c) {
        unsigned piv = rank;
        while (piv < 4 && !A[piv][c]) ++piv;
        if (piv == 4) continue;
        if (c == b.n) return false;   // rho adds a dimension
        for (unsigned j = 0; j <= b.n; ++j) std::swap(A[rank][j], A[piv][j]);
        for (unsigned i = rank + 1; i < 4; ++i) {
            const i128 a = A[i][c], p = A[rank][c];
            if (!a) continue;
            const i128 g = i128(gcd_u(mag(a), mag(p)));
            for (unsigned j = 0; j <= b.n; ++j) A[i][j] = A[i][j] * (p / g) - A[rank][j] * (a / g);
        }
        ++rank;
    }
    return true;
}

// ---- one formula ----

bool formula(uint64_t n, const uint32_t *tp, const int *te, unsigned tn, const uint64_t *excluded, unsigned nex,
             log_formula &out) noexcept {
    out = log_formula{};
    out.n = n;
    context C;
    C.excluded = excluded, C.nex = nex;
    auto allowed = [&](const gen::log_base_set &b, const uint64_t *elim, unsigned ne) {
        for (unsigned i = 0; i < b.n; ++i) {
            if (C.is_excluded(b.x[i])) return false;
            for (unsigned j = 0; j < ne; ++j)
                if (elim[j] == b.x[i]) return false;
        }
        return true;
    };
    double base = -1;
    for (const auto &b : gen::log_base_sets)
        if (b.n == 4 && allowed(b, nullptr, 0)) {
            base = b.cost;
            break;
        }
    if (base < 0) return false;
    pending t;
    for (unsigned i = 0; i < tn; ++i)   // n's primes ascend
        if (tp[i] > 7) {
            t.e[t.k++] = {tp[i], te[i], 1};
            if (tp[i] <= 97) t.mask |= 1u << big_index(tp[i]);
        }
    search S{C, base, std::numeric_limits<double>::infinity(), {}, {}, 0, 0, 0};
    S.go(t, 0);
    if (S.best == std::numeric_limits<double>::infinity()) return false;
    relation elim[elim_max];
    for (unsigned j = 0; j < S.nchosen; ++j)
        if (!relation_of(S.chosen[j], elim[j])) return false;
    // the cheapest set of the table's relations among 2, 3, 5, 7 with what is left in the span
    int64_t rho[4];
    if (!residual(tp, te, tn, elim, S.nchosen, rho)) return false;
    for (const auto &b : gen::log_base_sets) {
        if (!allowed(b, S.chosen, S.nchosen) || S.nchosen + b.n > constant_max_components || !in_span(b, rho)) continue;
        relation base_rel[4];
        const relation *R[constant_max_components];
        unsigned m = 0;
        for (unsigned j = 0; j < S.nchosen; ++j) R[m++] = &elim[j];
        bool ok = true;
        for (unsigned i = 0; i < b.n && ok; ++i) ok = relation_of(b.x[i], base_rel[i]), R[m++] = &base_rel[i];
        ratio c[constant_max_components];
        if (!ok || !solve(tp, te, tn, R, m, c)) continue;
        // the common denominator; the numerators; the terms with a nonzero coefficient
        u128 d = 1;
        for (unsigned j = 0; j < m; ++j)
            if (c[j].n) {
                const u128 g = gcd_u(d, u128(c[j].d));
                d = d / g * u128(c[j].d);
                if (d >> 40) return false;
            }
        for (unsigned j = 0; j < m; ++j) {
            if (!c[j].n) continue;
            const i128 a = c[j].n * i128(d / u128(c[j].d));
            if (mag(a) >> 28) return false;   // 4 a x below 2^63 (log_constant)
            out.term[out.count++] = {R[j]->x, int64_t(a)};
            out.cost += R[j]->cost;
        }
        out.d = int64_t(d);
        return out.count > 0;
    }
    return false;
}

}  // namespace

double log_relation_cost(uint64_t x) noexcept { return x == 0 ? zuniga_cost : 1 + cost_k / std::log2(double(x)); }

status log_formula_query(uint64_t n, log_formula &primary, log_formula &secondary) noexcept {
    primary = log_formula{}, secondary = log_formula{};
    if (n < 2 || n > log_n_max) return unsupported();
    nt::word_factor f[nt::word_factor_max];
    const unsigned k = nt::factor_word(n, f);
    uint32_t tp[nt::word_factor_max];
    int te[nt::word_factor_max];
    for (unsigned i = 0; i < k; ++i) tp[i] = uint32_t(f[i].p), te[i] = int(f[i].e);
    if (!formula(n, tp, te, k, nullptr, 0, primary)) return unsupported();
    uint64_t used[constant_max_components];
    for (unsigned i = 0; i < primary.count; ++i) used[i] = primary.term[i].x;
    if (!formula(n, tp, te, k, used, primary.count, secondary)) secondary = log_formula{};
    return ok_status();
}

constant_formula log_constant(const log_formula &L) noexcept {
    constant_formula f{};
    f.kind = terminal::ratio, f.n = L.count;
    bool zuniga = false;
    for (unsigned i = 0; i < L.count; ++i) zuniga |= L.term[i].x == 0;
    // (a / d) 2 acoth(x) = (a / d) 2 x S_x; (a / d) log 2 = (a / d) S / 2 (Zuniga's S = 2 log 2): over 2 d with it
    f.divisor = uint64_t(L.d) * (zuniga ? 2 : 1);
    for (unsigned i = 0; i < L.count; ++i) {
        const log_term &t = L.term[i];
        if (t.x == 0) {
            f.term[i] = log2_zuniga(), f.coeff[i] = t.a;
        } else {
            f.term[i] = acoth(t.x), f.coeff[i] = t.a * int64_t(t.x) * (zuniga ? 4 : 2);
        }
    }
    f.log2_value = std::log2(std::log(double(L.n))) + 1e-6;
    return f;
}

}  // namespace sbn4::series
