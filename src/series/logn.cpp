// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n)'s formula generator (series/logn.hpp; docs/design/logn.md 11).
#include "gen/entries.hpp"
#include "common/query_count.hpp"
#include "series/logn.hpp"
#include "nt/factor.hpp"
#include "series/catalog.hpp"
#include "series/gen/log_relations.hpp"
#include "common/algo.hpp"
#include <array>
#include <cmath>
#include <limits>

namespace sbn4::series {
namespace {

using i128 = __int128;
using u128 = unsigned __int128;

status unsupported(uint32_t id) noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = id;
    return s;
}

// ---- the cost model (tools/series/gen_log_relations.py: the same arithmetic) ----

constexpr double kappa = 1.095, rho = 1.906, nominal_bits = 33219280.95;
unsigned twos(u128 x) noexcept {
    const uint64_t lo = uint64_t(x);
    return lo ? unsigned(__builtin_ctzll(lo)) : 64 + unsigned(__builtin_ctzll(uint64_t(x >> 64)));
}
double zuniga_cost(uint64_t u, uint64_t v) noexcept {
    const uint64_t d = u - v;
    const u128 t = u128(u) + v;
    const double lu = std::log2(double(u)), lv = std::log2(double(v)), lt = std::log2(double(t)), ld = std::log2(double(d));
    const double lc = std::log2(6.0) + 2 * (lu + lv + lt);
    const double b = lc + std::log2(18.0) - 6 * ld;
    const double k = nominal_bits / b / 2;
    const double q = lc - double(1 + 2 * (twos(u) + twos(v) + twos(t))) + std::log2((6 * k - 1) * (6 * k - 5));
    const double r = 6 * (ld - double(twos(d))) + std::log2(k * (2 * k - 1));
    return kappa + (q + rho * r) / b;
}
double acoth_cost(uint64_t x) noexcept {
    const double lx = std::log2(double(x)), b = 2 * lx, k = nominal_bits / b / 2;
    const double q = 2 * (lx - double(twos(x))) + std::log2(2 * k + 1), r = std::log2(2 * k + 1);
    return kappa + (q + rho * r) / b;
}

// ---- relations ----

constexpr uint64_t small_base[5] = {2, 3, 5, 7, 11};
constexpr unsigned rel_big = 6;   // primes above 11 a relation brings at most (more: not offered)
// a relation: log(u / v), its exponents on 2, 3, 5, 7, 11 and on its primes above 11 (ascending)
struct relation {
    uint64_t u, v;
    double cost;
    uint32_t kind;
    int8_t small[5];
    uint8_t nb;
    uint64_t bp[rel_big];
    int8_t be[rel_big];
};

unsigned support_of(const relation &r) noexcept {
    unsigned s = 0;
    for (unsigned i = 0; i < 5; ++i)
        if (r.small[i]) s |= 1u << i;
    return s;
}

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
// the relation of u / v (u > v >= 1 coprime) with its series by the cost model; false past rel_big primes above 11
bool relation_of(uint64_t u, uint64_t v, relation &r) noexcept {
    r = relation{};
    r.u = u, r.v = v, r.cost = log_pair_cost(u, v, r.kind);
    auto put = [&](uint64_t p, int e) {
        if (!e) return true;
        for (unsigned i = 0; i < 5; ++i)
            if (small_base[i] == p) return r.small[i] = int8_t(e), true;
        if (r.nb == rel_big) return false;
        r.bp[r.nb] = p, r.be[r.nb] = int8_t(e), ++r.nb;
        return true;
    };
    {   // the table's pairs are 97-smooth: divisions by the primes to 97 (no factor_word)
        int a[25] = {}, b[25] = {};
        if (smooth_exponents(u, a) && smooth_exponents(v, b)) {
            for (unsigned i = 0; i < 25; ++i)
                if (!put(small_p[i], a[i] - b[i])) return false;
            return true;
        }
    }
    nt::word_factor a[nt::word_factor_max], b[nt::word_factor_max];
    const unsigned ka = nt::factor_word(u, a), kb = nt::factor_word(v, b);
    unsigned i = 0, j = 0;
    while (i < ka || j < kb) {   // (u, v coprime: no prime in both)
        if (j >= kb || (i < ka && a[i].p < b[j].p)) {
            if (!put(uint64_t(a[i].p), int(a[i].e))) return false;
            ++i;
        } else {
            if (!put(uint64_t(b[j].p), -int(b[j].e))) return false;
            ++j;
        }
    }
    return true;
}
// the relation of 2 acoth(x) = log((x + 1) / (x - 1)), the pair reduced (x odd: halves)
bool relation_of_x(uint64_t x, relation &r) noexcept {
    if (x < 2 || x > ~uint64_t(0) - 1) return false;
    const uint64_t g = x & 1 ? 2 : 1;
    return relation_of((x + 1) / g, (x - 1) / g, r);
}

// ---- the search's state: n's exponents on the primes above 11 still to take out, those on 2 .. 11 ----

constexpr unsigned cand_max = 24, cache_max = 16, big_none = ~0u;
constexpr unsigned pend_max = 40;
constexpr unsigned near_keep = 6;   // a large prime's near-smooth pairs offered

unsigned big_index(uint64_t p) noexcept {
    for (unsigned i = 0; i < gen::log_big_count; ++i)
        if (gen::log_big_prime[i] == p) return i;
    return big_none;
}
// a prime's estimated cost to take out: the table's (13 .. 97), else about a near-smooth pair's at its size
// (bench/runs/2026-11-04_logn2: medians 3.7 at 16 bits, 5.4 at 31, 8.3 at 48, 11.5 at 63)
double ec_of(uint64_t p) noexcept {
    return p <= 97 ? gen::log_big_ec[big_index(p)] : 1.7 + 0.13 * std::log2(double(p));
}
int64_t gcd_i(int64_t a, int64_t b) noexcept {
    a = a < 0 ? -a : a, b = b < 0 ? -b : b;
    while (b) {
        const int64_t t = a % b;
        a = b, b = t;
    }
    return a;
}
struct ratio64 {
    int64_t n, d;   // d > 0, lowest terms
};
constexpr int64_t coef_limit = int64_t(1) << 40;
// a - (fn / fd) e as a ratio within coef_limit
bool sub_scaled(ratio64 a, int64_t fn, int64_t fd, int64_t e, ratio64 &out) noexcept {
    const i128 n = i128(a.n) * fd - i128(fn) * e * a.d, d = i128(a.d) * fd;
    if (n == 0) return out = {0, 1}, true;
    i128 x = n < 0 ? -n : n, y = d;
    while (y) {
        const i128 t = x % y;
        x = y, y = t;
    }
    const i128 nn = n / x, dd = d / x;
    if (nn >= coef_limit || nn <= -coef_limit || dd >= coef_limit) return false;
    out = {int64_t(nn), int64_t(dd)};
    return true;
}

// sparse rational coefficients on the primes above 11, ascending (mask: the table's primes among them), and on 2, 3,
// 5, 7, 11
struct pending {
    struct entry {
        uint64_t p;
        int64_t n, d;   // d > 0, lowest terms, n != 0
    };
    unsigned k = 0;
    entry e[pend_max];
    uint32_t mask = 0;
    ratio64 small[5] = {{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}};
    uint64_t largest() const noexcept { return e[k - 1].p; }
    unsigned support() const noexcept {
        unsigned s = 0;
        for (unsigned i = 0; i < 5; ++i)
            if (small[i].n) s |= 1u << i;
        return s;
    }
};
// out = t - (t_q / r_q) r (q = t's largest prime, in r); false when it does not fit
bool reduce(const pending &t, const relation &r, pending &out) noexcept {
    out = pending{};
    const uint64_t q = t.largest();
    int64_t rq = 0;
    for (unsigned k = 0; k < r.nb; ++k)
        if (r.bp[k] == q) rq = r.be[k];
    const pending::entry &tq = t.e[t.k - 1];
    if (!rq) return false;
    int64_t fn = tq.n, fd = tq.d * rq;   // f = tq.n / (tq.d rq)
    if (fd < 0) fn = -fn, fd = -fd;
    const int64_t g = gcd_i(fn, fd);
    fn /= g, fd /= g;
    for (unsigned i = 0; i < 5; ++i)
        if (!sub_scaled(t.small[i], fn, fd, r.small[i], out.small[i])) return false;
    unsigned i = 0, j = 0;
    auto put = [&](uint64_t p, ratio64 v) {
        if (!v.n) return true;
        if (out.k == pend_max) return false;
        out.e[out.k++] = {p, v.n, v.d};
        if (p <= 97) out.mask |= 1u << big_index(p);
        return true;
    };
    while (i < t.k - 1 || j < r.nb) {   // t without q, minus f r (r's primes above 11 but q)
        while (j < r.nb && r.bp[j] == q) ++j;
        const bool ti = i < t.k - 1, rj = j < r.nb;
        if (!ti && !rj) break;
        ratio64 v;
        if (rj && (!ti || r.bp[j] < t.e[i].p)) {
            if (!sub_scaled({0, 1}, fn, fd, r.be[j], v) || !put(r.bp[j], v)) return false;
            ++j;
        } else if (ti && (!rj || t.e[i].p < r.bp[j])) {
            if (!put(t.e[i].p, {t.e[i].n, t.e[i].d})) return false;
            ++i;
        } else {
            if (!sub_scaled({t.e[i].n, t.e[i].d}, fn, fd, r.be[j], v) || !put(t.e[i].p, v)) return false;
            ++i, ++j;
        }
    }
    return true;
}

// ---- the choices for one prime above 97 ----

// log2 of 3, 5, 7, 11; the odd smooth table's entries (exponents in bytes)
constexpr double l3 = 1.5849625007211562, l5 = 2.3219280948873622, l7 = 2.8073549220576042, l11 = 3.4594316186372973;
double odd_log2(uint32_t w) noexcept {
    return double(w & 255) * l3 + double(w >> 8 & 255) * l5 + double(w >> 16 & 255) * l7 + double(w >> 24) * l11;
}
uint64_t odd_value(uint32_t w) noexcept {
    uint64_t o = 1;
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned k = 0; k < (w >> (8 * i) & 255); ++k) o *= small_base[i + 1];
    return o;
}
double frac(double x) noexcept { return x - std::floor(x); }

// the pairs q m / s, s = 2^j o the T-smooth numbers nearest q m for the nested T = {}, {3}, {3, 5}, {3, 5, 7},
// {3, 5, 7, 11} (m T-smooth with 2, below 2^10; o from the table's list of T): one relation takes q out; the near_keep
// best by cost plus the basis their support takes into out
unsigned near_smooth(uint64_t q, relation *out) noexcept {
    unsigned n = 0;
    double score[near_keep];
    auto offer = [&](const relation &r) {
        const double sc = r.cost + gen::log_support_cost[support_of(r)];
        if (n == near_keep && sc >= score[n - 1]) return;
        for (unsigned i = 0; i < n; ++i)
            if (out[i].u == r.u && out[i].v == r.v) return;
        unsigned j = n < near_keep ? n++ : n - 1;
        while (j > 0 && score[j - 1] > sc) out[j] = out[j - 1], score[j] = score[j - 1], --j;
        out[j] = r, score[j] = sc;
    };
    constexpr unsigned nested[5] = {0, 1, 3, 7, 15};   // the table's lists: {}, {3}, {3, 5}, {3, 5, 7}, all
    for (unsigned level = 0; level < 5; ++level) {
        const unsigned T = nested[level];
        const uint32_t first = gen::log_odd_first[level], count = gen::log_odd_first[level + 1] - first;
        const uint32_t *odd = gen::log_odd + first;
        // m = 2^a2 3^a3 5^a5 7^a7 11^a11 below 2^10 over T's primes and 2
        const uint64_t lim3 = T & 1 ? 1024 : 2, lim5 = T & 2 ? 1024 : 2, lim7 = T & 4 ? 1024 : 2, lim11 = T & 8 ? 1024 : 2;
        for (uint64_t m2 = 1, a2 = 0; m2 < 1024; m2 *= 2, ++a2)
            for (uint64_t m3 = m2, a3 = 0; m3 < 1024 && (m3 / m2) < lim3; m3 *= 3, ++a3)
                for (uint64_t m5 = m3, a5 = 0; m5 < 1024 && (m5 / m3) < lim5; m5 *= 5, ++a5)
                    for (uint64_t m7 = m5, a7 = 0; m7 < 1024 && (m7 / m5) < lim7; m7 *= 7, ++a7)
                        for (uint64_t m = m7, a11 = 0; m < 1024 && (m / m7) < lim11; m *= 11, ++a11) {
                            const u128 Tm = u128(q) * m;
                            if (Tm >> 64) continue;
                            const double lt = std::log2(double(uint64_t(Tm))), f = frac(lt);
                            // the odd parts nearest f in the fractional part of log2 (circular)
                            unsigned lo = 0, hi = count;
                            while (lo < hi) {
                                const unsigned mid = (lo + hi) / 2;
                                if (frac(odd_log2(odd[mid])) < f) lo = mid + 1;
                                else hi = mid;
                            }
                            const int me[5] = {int(a2), int(a3), int(a5), int(a7), int(a11)};
                            for (unsigned dj = 0; dj < 2 && dj < count; ++dj) {   // the two around f
                                const uint32_t w = odd[(lo + count + dj - 1) % count];
                                const double lw = odd_log2(w);
                                const long e2 = std::lround(lt - lw);
                                if (e2 < 0 || double(e2) + lw >= 63.99) continue;
                                const uint64_t s = odd_value(w) << e2;
                                const int se[5] = {int(e2), int(w & 255), int(w >> 8 & 255), int(w >> 16 & 255), int(w >> 24)};
                                // u / v = (q m) / s over their common factor
                                uint64_t A = uint64_t(Tm), B = s;
                                for (unsigned k = 0; k < 5; ++k)
                                    for (int c = sbn4::algo::min(me[k], se[k]); c > 0; --c) A /= small_base[k], B /= small_base[k];
                                const bool qtop = A > B;
                                const uint64_t u = qtop ? A : B, v = qtop ? B : A;
                                if (u / 2 >= v) continue;
                                relation r{};
                                r.u = u, r.v = v, r.cost = log_pair_cost(u, v, r.kind);
                                for (unsigned k = 0; k < 5; ++k) r.small[k] = int8_t(qtop ? me[k] - se[k] : se[k] - me[k]);
                                r.nb = 1, r.bp[0] = q, r.be[0] = int8_t(qtop ? 1 : -1);
                                offer(r);
                            }
                        }
    }
    return n;
}

// a prime above 97's relations: x = k q +- 1 (k to 16) and 2 q^2 - 1 whose other primes are below q, and the
// near-smooth pairs; by cost plus the ec of the primes they bring, the cand_max best (all of x's kept: a relation whose
// primes cancel with what is pending can look dear alone, 2000007 for 1000003)
struct prime_choices {
    uint64_t q;
    unsigned n;
    relation r[cand_max];
};

struct context {
    const log_term *excluded = nullptr;
    unsigned nex = 0;
    prime_choices cache[cache_max];
    unsigned ncache = 0;

    bool is_excluded(uint64_t u, uint64_t v) const noexcept {
        for (unsigned i = 0; i < nex; ++i)
            if (excluded[i].u == u && excluded[i].v == v) return true;
        return false;
    }
    void fill(uint64_t q, prime_choices &c) noexcept {
        c.q = q, c.n = 0;
        constexpr unsigned most = 2 * 16 + 1 + near_keep;
        relation all[most];
        double est[most];
        unsigned na = 0;
        auto admit = [&](const relation &r) {   // (exclusions apply at use: primary and secondary share the cache)
            bool has = false, smaller = true;
            double e = r.cost + gen::log_support_cost[support_of(r)];
            for (unsigned k = 0; k < r.nb; ++k)
                if (r.bp[k] == q) has = true;
                else if (r.bp[k] > q) smaller = false;
                else e += ec_of(r.bp[k]);
            for (unsigned i = 0; i < na; ++i)
                if (all[i].u == r.u && all[i].v == r.v) return;
            if (has && smaller) all[na] = r, est[na++] = e;
        };
        auto add = [&](u128 x) {
            relation r;
            if (x >= 2 && x < ~uint64_t(0) && relation_of_x(uint64_t(x), r)) admit(r);
        };
        const u128 Q = q;
        for (unsigned k = 1; k <= 16; ++k) add(k * Q - 1), add(k * Q + 1);
        if (Q * Q < (u128(1) << 63)) add(2 * Q * Q - 1);
        relation ns[near_keep];
        const unsigned nn = near_smooth(q, ns);
        for (unsigned i = 0; i < nn; ++i) admit(ns[i]);
        unsigned order[most];
        for (unsigned i = 0; i < na; ++i) order[i] = i;
        sbn4::algo::sort(order, order + na, [&](unsigned a, unsigned b) {
            if (est[a] != est[b]) return est[a] < est[b];
            return all[a].u != all[b].u ? all[a].u < all[b].u : all[a].v < all[b].v;
        });
        c.n = sbn4::algo::min(na, cand_max);
        for (unsigned i = 0; i < c.n; ++i) c.r[i] = all[order[i]];
    }
    const prime_choices *of(uint64_t q) noexcept {
        for (unsigned i = 0; i < ncache; ++i)
            if (cache[i].q == q) return &cache[i];
        if (ncache == cache_max) return nullptr;
        fill(q, cache[ncache]);
        return &cache[ncache++];
    }
    // the least cost of a relation taking q out (the search's bound)
    double least(uint64_t q) noexcept {
        if (q <= 97) {   // the table's relations for q ascend by cost
            const unsigned i = big_index(q);
            for (uint32_t k = gen::log_rel_first[i]; k < gen::log_rel_first[i + 1]; ++k)
                if (!is_excluded(gen::log_rel[k].u, gen::log_rel[k].v)) return gen::log_rel[k].cost;
            return -1;
        }
        const prime_choices *c = of(q);
        if (!c) return -1;
        double l = -1;
        for (unsigned i = 0; i < c->n; ++i)
            if (!is_excluded(c->r[i].u, c->r[i].v) && (l < 0 || c->r[i].cost < l)) l = c->r[i].cost;
        return l;
    }
};

// ---- the search: the largest prime above 11 out first, by exact reduction ----

constexpr unsigned elim_max = constant_max_components - 2;   // a basis of at least 2 but for log 2 alone
// 2026-11-03 (v1, bench/runs/2026-11-03_logn_gen): the other pending primes counted at half their least cost and
// 10000 nodes found formulas within 0.8 % of the best of every variant on average (14 % worst)
#ifndef SBN4_LOGN_BUDGET
#define SBN4_LOGN_BUDGET 10000
#define SBN4_LOGN_REST 0.5
#endif
constexpr unsigned node_budget = SBN4_LOGN_BUDGET;
constexpr double bound_rest = SBN4_LOGN_REST;
constexpr unsigned table_choices = 16;   // a table prime's: the best by cost plus the ec of the primes they bring

struct search {
    context &C;
    double best;
    relation cur[elim_max], chosen[elim_max];
    unsigned ncur, nchosen, nodes;

    // the choices for t's largest prime q, best estimate (its cost and the ec of what is left after it) first
    unsigned choices(const pending &t, relation *out, double *est) noexcept {
        const uint64_t q = t.largest();
        unsigned n = 0;
        auto consider = [&](const relation &r) {
            pending next;
            if (n == cand_max || !reduce(t, r, next)) return;
            // (a pending prime above 97 is taken out by a near-smooth pair, about: the basis of all five then)
            bool large = false;
            double e = r.cost;
            for (unsigned i = 0; i < next.k; ++i) e += ec_of(next.e[i].p), large |= next.e[i].p > 97;
            e += gen::log_support_cost[large ? 31 : next.support()];
            unsigned j = n++;
            while (j > 0 && (est[j - 1] > e || (est[j - 1] == e && out[j - 1].u > r.u))) out[j] = out[j - 1], est[j] = est[j - 1], --j;
            out[j] = r, est[j] = e;
        };
        if (q <= 97) {
            const unsigned i = big_index(q);
            struct pick {
                uint32_t k;
                double est;
            } top[table_choices];
            unsigned nt = 0;
            for (uint32_t k = gen::log_rel_first[i]; k < gen::log_rel_first[i + 1]; ++k) {
                const gen::log_relation &g = gen::log_rel[k];
                if (C.is_excluded(g.u, g.v)) continue;
                double e = g.cost;
                for (uint32_t m = g.mask_kind & 0x7fffffff & ~t.mask; m; m &= m - 1) e += gen::log_big_ec[__builtin_ctz(m)];
                if (nt == table_choices && e >= top[nt - 1].est) continue;
                unsigned j = nt < table_choices ? nt++ : nt - 1;
                while (j > 0 && top[j - 1].est > e) top[j] = top[j - 1], --j;
                top[j] = {k, e};
            }
            for (unsigned j = 0; j < nt; ++j) {
                relation r;
                if (relation_of(gen::log_rel[top[j].k].u, gen::log_rel[top[j].k].v, r)) consider(r);
            }
        } else {
            const prime_choices *c = C.of(q);
            if (!c) return 0;
            for (unsigned j = 0; j < c->n; ++j)
                if (!C.is_excluded(c->r[j].u, c->r[j].v)) consider(c->r[j]);
        }
        return n;
    }

    void go(const pending &t, double cost) noexcept {
        if (++nodes > node_budget) return;
        if (!t.k) {   // the basis estimated by the residual's support
            const double total = cost + gen::log_support_cost[t.support()];
            if (total < best) {
                best = total, nchosen = ncur;
                sbn4::algo::copy(cur, cur + ncur, chosen);
            }
            return;
        }
        // a bound: one relation for the largest prime, each other pending one its own unless it cancels (at
        // bound_rest of its least cost), and a basis of one series at least
        double l = C.least(t.largest());
        if (l < 0) return;
        for (unsigned i = 0; i + 1 < t.k; ++i) {
            const double li = C.least(t.e[i].p);
            if (li < 0) return;
            l += bound_rest * li;
        }
        if (cost + l + gen::log_support_cost[1] >= best || ncur == elim_max) return;
        relation ch[cand_max];
        double est[cand_max];
        const unsigned nc = choices(t, ch, est);
        for (unsigned i = 0; i < nc; ++i) {
            pending next;
            if (!reduce(t, ch[i], next)) continue;
            cur[ncur++] = ch[i];
            go(next, cost + ch[i].cost);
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
bool solve(const uint64_t *tp, const int *te, unsigned tn, const relation *const *R, unsigned m, ratio *c) noexcept {
    uint64_t primes[rows_max];
    unsigned np = 0;
    auto add_prime = [&](uint64_t p) {
        for (unsigned i = 0; i < np; ++i)
            if (primes[i] == p) return true;
        if (np == rows_max) return false;
        primes[np++] = p;
        return true;
    };
    for (uint64_t p : small_base) add_prime(p);
    for (unsigned i = 0; i < tn; ++i)
        if (!add_prime(tp[i])) return false;
    for (unsigned j = 0; j < m; ++j)
        for (unsigned k = 0; k < R[j]->nb; ++k)
            if (!add_prime(R[j]->bp[k])) return false;
    ratio A[rows_max][cols_max];
    for (unsigned i = 0; i < np; ++i) {
        for (unsigned j = 0; j <= m; ++j) A[i][j] = {0, 1};
        for (unsigned j = 0; j < m; ++j) {
            if (i < 5) A[i][j] = {R[j]->small[i], 1};
            for (unsigned k = 0; k < R[j]->nb; ++k)
                if (R[j]->bp[k] == primes[i]) A[i][j] = {R[j]->be[k], 1};
        }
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

// ---- the basis ----

// rho (what the eliminating relations leave on 2, 3, 5, 7, 11) as integers
bool residual_int(const pending &t, int64_t (&rho)[5]) noexcept {
    int64_t l = 1;
    for (const ratio64 &r : t.small) {
        l = l / gcd_i(l, r.d) * r.d;
        if (l > (int64_t(1) << 40)) return false;
    }
    for (unsigned i = 0; i < 5; ++i) {
        const i128 v = i128(t.small[i].n) * (l / t.small[i].d);
        if (mag(v) >> 50) return false;
        rho[i] = int64_t(v);
    }
    return true;
}
// rho in the span of the set's pairs (independent): rank of [B | rho] = |B|, fraction-free on small integers
bool in_span(const gen::log_base_set &b, const int64_t (&rho)[5]) noexcept {
    i128 A[5][6];
    for (unsigned j = 0; j < b.n; ++j)
        for (unsigned i = 0; i < 5; ++i) A[i][j] = gen::log_base_pairs[b.i[j]].e[i];
    for (unsigned i = 0; i < 5; ++i) A[i][b.n] = rho[i];
    unsigned rank = 0;
    for (unsigned c = 0; c <= b.n && rank < 5; ++c) {
        unsigned piv = rank;
        while (piv < 5 && !A[piv][c]) ++piv;
        if (piv == 5) continue;
        if (c == b.n) return false;   // rho adds a dimension
        for (unsigned j = 0; j <= b.n; ++j) std::swap(A[rank][j], A[piv][j]);
        for (unsigned i = rank + 1; i < 5; ++i) {
            const i128 a = A[i][c], p = A[rank][c];
            if (!a) continue;
            const i128 g = i128(gcd_u(mag(a), mag(p)));
            for (unsigned j = 0; j <= b.n; ++j) A[i][j] = A[i][j] * (p / g) - A[rank][j] * (a / g);
        }
        ++rank;
    }
    return true;
}
relation base_relation(unsigned i) noexcept {
    const gen::log_base_pair &b = gen::log_base_pairs[i];
    relation r{};
    r.u = b.r.u, r.v = b.r.v, r.cost = b.r.cost, r.kind = b.r.kind;
    for (unsigned k = 0; k < 5; ++k) r.small[k] = b.e[k];
    return r;
}

// ---- one formula ----

bool formula(context &C, uint64_t n, const uint64_t *tp, const int *te, unsigned tn, log_formula &out) noexcept {
    out = log_formula{};
    out.n = n;
    pending t;
    for (unsigned i = 0; i < tn; ++i) {   // n's primes ascend
        const unsigned b = tp[i] == 2 ? 0 : tp[i] == 3 ? 1 : tp[i] == 5 ? 2 : tp[i] == 7 ? 3 : tp[i] == 11 ? 4 : 5;
        if (b < 5) {
            t.small[b] = {te[i], 1};
            continue;
        }
        t.e[t.k++] = {tp[i], te[i], 1};
        if (tp[i] <= 97) t.mask |= 1u << big_index(tp[i]);
    }
    search S{C, std::numeric_limits<double>::infinity(), {}, {}, 0, 0, 0};
    S.go(t, 0);
    if (S.best == std::numeric_limits<double>::infinity()) return false;
    // the residual after the chosen relations, then the cheapest allowed set whose span holds it
    pending r = t;
    for (unsigned j = 0; j < S.nchosen; ++j) {
        pending next;
        if (!reduce(r, S.chosen[j], next)) return false;
        r = next;
    }
    int64_t rho[5];
    if (r.k || !residual_int(r, rho)) return false;
    for (const gen::log_base_set &b : gen::log_base_sets) {
        if (S.nchosen + b.n > constant_max_components || !in_span(b, rho)) continue;
        bool allowed = true;
        for (unsigned i = 0; i < b.n; ++i)
            allowed = allowed && !C.is_excluded(gen::log_base_pairs[b.i[i]].r.u, gen::log_base_pairs[b.i[i]].r.v);
        if (!allowed) continue;
        relation base_rel[5];
        const relation *R[constant_max_components];
        unsigned m = 0;
        for (unsigned j = 0; j < S.nchosen; ++j) R[m++] = &S.chosen[j];
        for (unsigned i = 0; i < b.n; ++i) base_rel[i] = base_relation(b.i[i]), R[m++] = &base_rel[i];
        ratio c[constant_max_components];
        if (!solve(tp, te, tn, R, m, c)) continue;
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
            if (mag(a) >> 40) return false;
            out.term[out.count++] = {R[j]->u, R[j]->v, int64_t(a), R[j]->kind, 0};
            out.cost += R[j]->cost;
        }
        out.d = int64_t(d);
        return out.count > 0;
    }
    return false;
}

}  // namespace

unsigned log_prime_relations(uint64_t q, log_term *out, unsigned max) noexcept {
    if (q <= 97 || max == 0) return 0;
    context C;
    prime_choices pc;
    C.fill(q, pc);
    unsigned n = 0;
    for (unsigned i = 0; i < pc.n && n < max; ++i) out[n++] = log_term{pc.r[i].u, pc.r[i].v, 1, pc.r[i].kind, 0};
    return n;
}

double log_pair_cost(uint64_t u, uint64_t v, uint32_t &kind) noexcept {
    const double z = zuniga_cost(u, v);
    kind = 0;
    const uint64_t d = u - v;
    const u128 s = u128(u) + v;
    if (d <= 2 && s % d == 0 && s / d < ~uint64_t(0)) {
        const double a = acoth_cost(uint64_t(s / d));
        if (a < z) return kind = 1, a;
    }
    return z;
}

status log_formula_query(uint64_t n, log_formula &primary, log_formula &secondary) noexcept {
    SBN4_COUNT_QUERY(log_formula);
    primary = log_formula{}, secondary = log_formula{};
    if (n < 2) return unsupported(spec::limit_logn_argument.id);
    nt::word_factor f[nt::word_factor_max];
    const unsigned k = nt::factor_word(n, f);
    uint64_t tp[nt::word_factor_max];
    int te[nt::word_factor_max];
    for (unsigned i = 0; i < k; ++i) tp[i] = uint64_t(f[i].p), te[i] = int(f[i].e);
    context C;   // (the large primes' choices for both formulas)
    if (!formula(C, n, tp, te, k, primary)) return unsupported(spec::limit_logn_formula.id);
    C.excluded = primary.term, C.nex = primary.count;
    if (!formula(C, n, tp, te, k, secondary)) secondary = log_formula{};
    return ok_status();
}

constant_formula log_constant(const log_formula &L) noexcept {
    // (a / d) log(u / v) over 2 d: Zuniga's S = 2 log(u / v) / (u - v), times a (u - v); acoth's S = acoth(x) / x,
    // log(u / v) = 2 x S, times 4 a x; a coefficient past 2^62 takes P's constant instead (S = 2 log(u / v), times a;
    // S = acoth(x), times 4 a)
    constant_formula f{};
    f.kind = terminal::ratio, f.n = L.count;
    f.divisor = 2 * uint64_t(L.d);
    constexpr u128 lim = u128(1) << 62;
    for (unsigned i = 0; i < L.count; ++i) {
        const log_term &t = L.term[i];
        const u128 am = u128(t.a < 0 ? -t.a : t.a);
        if (t.kind == 0) {
            f.term[i] = zuniga_log(t.u, t.v);
            if (am * (t.u - t.v) < lim) f.coeff[i] = t.a * int64_t(t.u - t.v);
            else f.term[i] = times_constant(f.term[i], t.u - t.v), f.coeff[i] = t.a;
        } else {
            const uint64_t x = uint64_t((u128(t.u) + t.v) / (t.u - t.v));
            f.term[i] = acoth(x);
            if (am * x < lim / 4) f.coeff[i] = 4 * t.a * int64_t(x);
            else f.term[i] = times_constant(f.term[i], x), f.coeff[i] = 4 * t.a;
        }
    }
    f.log2_value = std::log2(std::log(double(L.n))) + 1e-6;
    return f;
}

}  // namespace sbn4::series
