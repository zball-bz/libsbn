// SPDX-License-Identifier: LGPL-3.0-or-later
// The bodies of plan/fexp_parts.hpp (its comments there): one copy for exp, log and trig (contract 03).
#include "common/algo.hpp"
#include "plan/fexp_parts.hpp"
#include <cstring>

namespace sbn4::plan::fparts {

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}
double lgfact_lb(double m) noexcept {
    return (m * std::log(m) - m + 0.5 * std::log(6.283185307179586 * m)) * 1.4426950408889634 * (1 - 1e-12) - 1;
}
uint64_t terms_bits(int64_t db, int64_t Wd) noexcept {
    const double need = 64.0 * double(Wd + 1) + 4;
    auto ok = [&](uint64_t N) { return double(N + 1) * double(db) + lgfact_lb(double(N + 1)) >= need; };
    uint64_t lo = 1, hi = 1;
    while (!ok(hi)) hi *= 2;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (ok(mid)) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
int blocks_of(int N) noexcept {
    int m = 1;
    while ((m + 1) * (m + 1) * 3 <= 2 * N) ++m;
    m = m < 4 ? 4 : m > MMAX ? MMAX : m;
    return m > N + 1 ? N + 1 : m;
}
// arena_of's tables (every entry kept): the folded chunk's (u of one limb, N0 terms), a deeper one's (L N <= Wd + 2)
static int64_t table0(int64_t Wd, int64_t cap) noexcept {
    const uint64_t N0 = terms_bits(-NFOLD_BITS, Wd);
    int64_t t = 0;
    for (int i = 0; (uint64_t(1) << i) < N0; ++i) t += sbn4::algo::min(cap + 1, (int64_t(1) << i) + 1);
    return t;
}
static int64_t table1(int64_t Wd, int64_t cap) noexcept {
    const uint64_t N1 = terms_for(1, Wd);
    int64_t t = 0;
    for (int j = 0; (uint64_t(1) << j) < N1; ++j) t += sbn4::algo::min(cap + 1, ((Wd + 2) >> j) + 1);
    return t;
}
int64_t arena_of(int64_t Wd, int64_t cap, bool right_first, bool lazy, bool table) noexcept {
    // (left first: a node at depth d has at most 2N / 2^d terms, its pending left part as many; right first: the
    // pending right part at most half a node's, N / 2^max(d, 1)); upto: the depths 0 .. upto alone
    auto stack = [&](uint64_t N, auto &&sn, int upto = DEPTH) {
        int64_t sum = 0;
        for (int d = 0; d < DEPTH && d <= upto; ++d) {
            const uint64_t n = right_first ? N >> (d < 1 ? 1 : d) : d == 0 ? N : sbn4::algo::min<uint64_t>(N, (2 * N) >> d);
            if (n <= 1) break;
            const int64_t q = qb(n, N);
            sum += sbn4::algo::min(cap + 2, q + sn(n, d) + 3) + sbn4::algo::min(cap + 2, q + 1);
        }
        return sum;
    };
    const uint64_t N0 = terms_bits(-NFOLD_BITS, Wd), N1 = terms_for(1, Wd);   // (N0: the folded chunk's, the largest)
    auto s0 = [](uint64_t n, int) { return int64_t(n) + NFOLD_EXTRA; };
    auto s1 = [&](uint64_t, int d) { return d == 0 ? 2 * (Wd + 2) : (4 * (Wd + 2)) >> d; };
    if (!table) return sbn4::algo::max(stack(N0, s0), stack(N1, s1));   // (a forked node's: the pending values alone)
    if (lazy) {
        // (lean, docs/proofs/fp-exp.md 26: the table's entries of at most cap / 2 limbs, each the double of the one
        // before, so at most cap + one limb each; a merge with a later entry squares it on the arena's top, cap + 1
        // limbs above the pending values of its depth and those above it. Such a node has more than (cap / 2 - 1) / L
        // terms (2^i > that for an entry i not kept), at most 2N / 2^d at depth d: the folded chunk (L = 1) where
        // 2N0 / 2^d > cap / 2 - 1, a deeper one (L N <= Wd + 2) where 2^(1 - d) > (cap / 2 - 1) / (Wd + 2), d <= 1)
        auto upto = [&](uint64_t N, double per) {
            int d = 0;
            while (d + 1 < DEPTH && double((2 * N) >> (d + 1)) > per) ++d;
            return double(N) > per ? d : -1;
        };
        const int d0 = upto(N0, double(cap / 2 - 1)), d1 = 1;
        int64_t t0 = 0;
        for (int i = 0; (uint64_t(1) << i) < N0 && (int64_t(1) << i) + 1 <= cap / 2; ++i) t0 += (int64_t(1) << i) + 1;
        const int64_t t1 = cap + DEPTH;
        const int64_t a0 = t0 + sbn4::algo::max(stack(N0, s0), d0 < 0 ? 0 : stack(N0, s0, d0) + cap + 1);
        const int64_t a1 = t1 + sbn4::algo::max(stack(N1, s1), stack(N1, s1, d1) + cap + 1);
        return sbn4::algo::max(a0, a1);
    }
    return sbn4::algo::max(stack(N0, s0) + table0(Wd, cap), stack(N1, s1) + table1(Wd, cap));
}
int64_t arena_table_of(int64_t Wd, int64_t cap) noexcept { return sbn4::algo::max(table0(Wd, cap), table1(Wd, cap)); }
fxr tiny_cubic(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, int sq, limb d3, bool plus, limb *acc, limb *X2,
               limb *X3) noexcept {
    const int64_t G = L2 - 1, nx = fp::len(x.ns), nt = nx < k + 3 ? nx : k + 3, n = x.e - G + 1;
    const limb *xt = x.d + (nx - nt);
    const int64_t et = x.e - nt;   // xt's value xt B^et
    for (int64_t i = 0; i < n + 2; ++i) acc[i] = 0;
    // acc +-= floor(v B^ve / 2^shr) on grid G (v's limb i at ve + i - G; shr bits right first)
    auto add_at = [&](const limb *v, int64_t vn, int64_t ve, int shr, bool sub) {
        unsigned long long cy = 0;
        for (int64_t j = 0; j < n + 1; ++j) {   // acc's limb j: bits of v 2^-shr at grid G + j
            const int64_t at = G + j - ve;   // v's limb index (before the shift)
            auto vl = [&](int64_t i) { return i >= 0 && i < vn ? v[i] : limb(0); };
            const limb w = shr ? (vl(at) >> shr) | (vl(at + 1) << (64 - shr)) : vl(at);
            acc[j] = sub ? __builtin_subcll(acc[j], w, cy, &cy) : __builtin_addcll(acc[j], w, cy, &cy);
        }
    };
    const bool neg = x.ns & fp::sign_bit;
    add_at(x.d, nx, x.e - nx, 0, false);
    // xt^2 (2 nt limbs, value B^(2 et)) on the slot; sq x^2 / 2 against x's sign (|expm1(x)| = |x| -+ x^2 / 2 + ...,
    // |log1p(x)| = |x| +- x^2 / 2 + ...)
    limb *P = c.b.prod;
    mulx(c, P, xt, nt, xt, nt);
    if (sq) add_at(P, 2 * nt, 2 * et, 1, (sq > 0) == neg);
    // x^3 = (x^2's top m2 limbs) xt, / d3 on grid G: floor(X3 B^e3 / d3) by div1 on the grid-extended integer. x^2's
    // dropped limbs cost below B^(2 x.e - m2) |x| < B^(3 x.e - m2) <= B^(G - 1): m2 = 3 x.e - G + 1, or all of x^2 (a short
    // x with a small top limb has x^2's top limbs zero: its top nt alone lost x^3, 2026-11-05); m2 <= 2 x.e + k + 2 <= k / 3
    // + 5 limbs (tiny: x.e <= -k / 3 + 4 / 3)
    const int64_t m2 = sbn4::algo::min<int64_t>(2 * nt, sbn4::algo::max<int64_t>(1, 3 * x.e - G + 1));
    std::memcpy(X2, P + (2 * nt - m2), size_t(m2) * 8);
    mulx(c, P, X2, m2, xt, nt);
    const int64_t e3 = 3 * et + (2 * nt - m2), n3 = m2 + nt;   // x^3's value P B^e3
    // x^3 / d3 at grid G: the limbs from G up (those below dropped: < 1 unit of G), then div1 by d3
    for (int64_t j = 0; j < n + 1; ++j) {
        const int64_t i = G + j - e3;
        X3[j] = i >= 0 && i < n3 ? P[i] : 0;
    }
    xp::div1(X3, X3, n + 1, d3);
    add_at(X3, n + 1, G, 0, !plus);
    // the sign: x's; the magnitude acc on grid G, cut to L2 (floor): z = acc / B (limbs 1 .. n), at most k limbs
    int64_t m = n;
    while (m && !acc[m]) --m;
    if (!m) return fxr{0, 0};
    if (m > k) m = k;
    for (int64_t i = 0; i < m; ++i) z[i] = acc[i + 1];
    while (m && !z[m - 1]) --m;
    return m ? fxr{L2 + m, uint64_t(m) | (x.ns & fp::sign_bit)} : fxr{0, 0};
}

void mulx(ctx &c, limb *r, const limb *a, int64_t an, const limb *b, int64_t bn) noexcept {
#ifdef EXP_CHUNK_TRACE
    const auto m0 = std::chrono::steady_clock::now();
    struct mtrace {
        ctx &c;
        int64_t an, bn;
        bool sq;
        std::chrono::steady_clock::time_point m0;
        ~mtrace() {
            const int k = sbn4::algo::min(63, int(2 * std::log2(double(an + bn))));
            tacc.meas[k] += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - m0).count();
            tacc.pred[k] += mul_cost_ns(*c.tu, uint64_t(an), uint64_t(bn), c.rule.threads, c.rule.loaded ? c.busy : 0);
            ++tacc.cnt[k];
        }
    } mt{c, an, bn, a == b && an == bn, m0};
#endif
    if (a == b && an == bn && an > 0) {
        const mul_need need = mul_need_of(size_t(an), size_t(an), true, c.rule);
        if (need.stack <= c.S.need.stack && (need.frame <= c.S.need.frame || need.frame <= c.e->stack.room(1)))
            return mul_by_rule(*c.e, r, a, size_t(an), a, size_t(an), true, c.rule);
    }
    slot_product(*c.e, r, a, size_t(an), b, size_t(bn), c.S, c.rule);
}
void hmul(ctx &c, limb *r, const limb *a, const limb *b, int64_t n) noexcept {
    int64_t na = n, nb = n;
    while (na && !a[na - 1]) --na;
    while (nb && !b[nb - 1]) --nb;
    const int64_t m = na + nb - n;
    if (m <= 0) {
        std::memset(r, 0, size_t(n) * 8);
        return;
    }
    if (m < n) std::memset(r + m, 0, size_t(n - m) * 8);
    // Use core::mulhigh below its empirical crossover against mul_call/sqr_call (288 mul / 448 sqr on znver5;
    // error 0 or 1 ulp matches core/fp/exp_parts.hpp's series_rect/series_odd contract).
    constexpr int64_t mh_mul_max = 288, mh_sqr_max = 448;
    if (na == n && nb == n) {
        if (a == b ? n <= mh_sqr_max : n <= mh_mul_max) {
            core::mulhigh(r, a, b, size_t(n));
            return;
        }
        mulx(c, c.b.prod, a, n, b, n);
        std::memcpy(r, c.b.prod + n, size_t(n) * 8);
        return;
    }
    // Both operands have leading zeros: top (m + 1) limbs suffice (dropped tail < 3 + mulhigh <= 1 in guard limb -> <= 1 ulp in r[0..m)).
    if (na > m && nb > m) {
        const int64_t w = m + 1;
        const limb *ap = a + (na - w), *bp = b + (nb - w);
        if (a == b ? w <= mh_sqr_max : w <= mh_mul_max) {
            core::mulhigh(c.b.prod, ap, bp, size_t(w));
            std::memcpy(r, c.b.prod + 1, size_t(m) * 8);
            return;
        }
        mulx(c, c.b.prod, ap, w, bp, w);
        std::memcpy(r, c.b.prod + w + 1, size_t(m) * 8);
        return;
    }
    mulx(c, c.b.prod, a, na, b, nb);
    std::memcpy(r, c.b.prod + n, size_t(m) * 8);
}
logsrc table_src() noexcept { return logsrc{NP, tb::plog_primes, &tb::plog[0][0], tb::plog_limbs + 1, tb::plog_limbs}; }
logsrc basis_src(const fp_exp_basis &b) noexcept {
    return logsrc{int(b.head->n), b.primes, b.logs, b.head->L + 1, b.head->L};
}
void dot(limb *acc, const limb *base, int64_t w, const int64_t *c, const logsrc &src) noexcept {
    for (int64_t i = 0; i < w; ++i) acc[i] = base[i];
    acc[w] = acc[w + 1] = 0;
    for (int j = 0; j < src.n; ++j) {
        if (!c[j]) continue;
        const limb *L = src.row(j) + (src.L - w);
        if (c[j] > 0) acc[w + 1] -= core::submul_1(acc, L, size_t(w + 1), limb(c[j]));
        else acc[w + 1] += core::addmul_1(acc, L, size_t(w + 1), limb(-c[j]));
    }
}
double to_double(const limb *acc, int64_t w) noexcept {   // acc's value (approximately)
    const bool neg = acc[w + 1] >> 63;
    double d = 0;
    for (int64_t i = w + 1; i >= (w > 3 ? w - 3 : 0); --i) {
        const limb v = neg ? ~acc[i] : acc[i];
        d += std::ldexp(double(v), int(64 * (i - w)));
    }
    return neg ? -d : d;
}
bool negate_if(limb *acc, int64_t w) noexcept {
    if (!(acc[w + 1] >> 63)) return false;
    unsigned long long cy = 1;
    for (int64_t i = 0; i < w + 2; ++i) acc[i] = __builtin_addcll(~acc[i], 0, cy, &cy);
    return true;
}
bool reduce_primes(const limb *tw, int64_t Wd, int64_t *c, limb *acc, double maxw) noexcept {
    const logsrc src = table_src();
    for (int j = 0; j < NP; ++j) c[j] = 0;
    const int64_t w6 = Wd < 6 ? Wd : 6;
    limb a6[8];
    dot(a6, tw + (Wd - w6), w6, c, src);
    double dx = to_double(a6, w6);
    static_assert(NP == 13 && tb::plog_primes[0] == 2 && tb::plog_primes[12] == 41, "plog_primes table changed");
    static constexpr double lg[NP] = {
        1.0,                 // log2(2)
        0x1.95c01a39fbd68p+0,// log2(3) (exact IEEE-754 double, matches std::log2(3.0))
        2.321928094887362,   // log2(5)
        2.807354922057604,   // log2(7)
        3.4594316186372973,  // log2(11)
        3.700439718141092,   // log2(13)
        4.087462841250339,   // log2(17)
        4.247927513443585,   // log2(19)
        4.523561956057013,   // log2(23)
        4.857980995127572,   // log2(29)
        4.954196310386875,   // log2(31)
        5.20945336562895,    // log2(37)
        5.357552004618084,   // log2(41)
    };
    for (int i = 0; i < tb::exp_rel_count; ++i) {
        const double e = tb::exp_rel_eps[i], k = std::floor(dx / e + 0.5);
        if (k != 0) {
            int64_t nc[NP];
            double w = 0;
            for (int j = 0; j < NP; ++j) {
                nc[j] = c[j] + int64_t(k) * tb::exp_rel[i][j];
                if (j) w += double(nc[j] < 0 ? -nc[j] : nc[j]) * lg[j];
            }
            if (w > maxw) break;
            for (int j = 0; j < NP; ++j) c[j] = nc[j];
            dx -= k * e;
        }
        if (i % 8 == 7) {
            dot(a6, tw + (Wd - w6), w6, c, src);
            dx = to_double(a6, w6);
        }
    }
    dot(acc, tw, Wd, c, src);
    return negate_if(acc, Wd);
}
level_view level_of(const fp_exp_basis &b, uint32_t i) noexcept {
    const unsigned n = b.head->n;
    const uint64_t *w = b.levels + uint64_t(i) * fp_exp_basis_level_words(n);
    const uint64_t uw = (uint64_t(n) * n + 1) / 2;
    return level_view{int64_t(w[0]), reinterpret_cast<const int32_t *>(w + 1), reinterpret_cast<const double *>(w + 1 + uw),
                      reinterpret_cast<const double *>(w + 1 + uw + uint64_t(n) * (n + 1))};
}
double scaled_value(const limb *acc, int64_t w, int64_t sigma) noexcept {
    const bool neg = acc[w + 1] >> 63;
    auto at = [&](int64_t j) { return neg ? ~acc[j] : acc[j]; };   // (|acc| less an ulp for a negative one)
    int64_t i = w + 1;
    while (i > 0 && !at(i)) --i;
    double d = 0;
    for (int64_t j = i; j >= 0 && j >= i - 1; --j) d += std::ldexp(double(at(j)), int(64 * (j - w) + sigma));
    return neg ? -d : d;
}
void babai(const fp_exp_basis &b, const limb *tw, int64_t Wd, double maxw, int64_t *c) noexcept {
    const logsrc src = basis_src(b);
    const int n = src.n;
    int64_t cur[PMAX];
    double lg[PMAX], tau[PMAX + 1];
    for (int j = 0; j < n; ++j) cur[j] = c[j] = 0, lg[j] = std::log2(double(src.primes[j]));
    constexpr int64_t WL = 24;   // the residual's limbs at most (sigma below 64 (WL - 2) - 127)
    limb a[WL + 2];
    for (uint32_t li = 0; li < b.head->levels; ++li) {
        const level_view lv = level_of(b, li);
        if (!lv.sigma || lv.sigma + 127 >= 64 * (WL - 2)) break;
        const int64_t wl = sbn4::algo::min<int64_t>(Wd, (lv.sigma + 127) / 64 + 2);
        dot(a, tw + (Wd - wl), wl, cur, src);
        for (int j = 0; j < n; ++j) tau[j] = -double(b.omega[j]) * double(cur[j]);
        tau[n] = scaled_value(a, wl, lv.sigma);
        bool bad = false;
        for (int r = n - 1; r >= 0; --r) {
            const double *q = lv.Q + int64_t(r) * (n + 1);
            double sum = 0;
            for (int j = 0; j <= n; ++j) sum += tau[j] * q[j];
            const double m = std::nearbyint(sum);
            if (m == 0) continue;
            if (!(std::fabs(m) < 0x1p24)) {   // (|U| < 2^31: the products within 2^55)
                bad = true;
                break;
            }
            const int32_t *u = lv.U + int64_t(r) * n;
            for (int j = 0; j < n; ++j) {
                cur[j] += int64_t(m) * u[j];
                tau[j] -= m * double(b.omega[j]) * double(u[j]);
            }
            tau[n] -= m * lv.vl[r];
        }
        double w = 0;
        for (int j = 1; j < n; ++j) {
            if (cur[j] > (int64_t(1) << 40) || cur[j] < -(int64_t(1) << 40)) bad = true;
            w += double(cur[j] < 0 ? -cur[j] : cur[j]) * lg[j];
        }
        if (bad || w > maxw || cur[0] > (int64_t(1) << 40) || cur[0] < -(int64_t(1) << 40)) break;
        dot(a, tw + (Wd - wl), wl, cur, src);
        if (!(std::fabs(scaled_value(a, wl, 0)) < 0.5)) break;
        for (int j = 0; j < n; ++j) c[j] = cur[j];
    }
}
void shift_up(val &v, int64_t bits) noexcept {
    v.e += bits >> 6;
    const unsigned r = unsigned(bits & 63);
    if (!r || !v.n) return;
    limb hi = 0;
    for (int64_t i = 0; i < v.n; ++i) {
        const limb w = v.p[i];
        v.p[i] = (w << r) | hi;
        hi = w >> (64 - r);
    }
    if (hi) v.p[v.n++] = hi;
}
void vmul(ctx &c, val &dst, const val &a, const val &b) noexcept {
    if (!a.n || !b.n) {
        dst.n = 0, dst.e = 0;
        return;
    }
    mulx(c, c.b.prod, a.p, a.n, b.p, b.n);
    int64_t n = a.n + b.n, e = a.e + b.e;
    while (n && !c.b.prod[n - 1]) --n;
    const int64_t d = n > c.cut ? n - c.cut : 0;
    std::memcpy(dst.p, c.b.prod + d, size_t(n - d) * 8);
    dst.n = n - d, dst.e = e + d;
}
val vmul_view(ctx &c, const val &a, const val &b) noexcept {
    if (!a.n || !b.n) return val{c.b.prod, 0, 0};
    mulx(c, c.b.prod, a.p, a.n, b.p, b.n);
    int64_t n = a.n + b.n;
    while (n && !c.b.prod[n - 1]) --n;
    const int64_t d = n > c.cut ? n - c.cut : 0;
    return val{c.b.prod + d, n - d, a.e + b.e + d};
}
void vadd_in(ctx &c, val &a, const val &b, int64_t room) noexcept {
    if (!b.n) return;
    if (!a.n) {
        std::memcpy(a.p, b.p, size_t(b.n) * 8);
        a.n = b.n, a.e = b.e;
        return;
    }
    const int64_t top = sbn4::algo::max(a.e + a.n, b.e + b.n), lo = sbn4::algo::max(sbn4::algo::min(a.e, b.e), top - c.cut - 1);
    const int64_t n = top - lo + 1;
    SBN4_CHECKED_INVARIANT(n <= room, "fp exp: a sum within its room");
    // a's limbs from lo at their place (moved within its rooms), zeros around them, then + b's from lo
    const int64_t as = sbn4::algo::max<int64_t>(0, lo - a.e), ao = a.e + as - lo, an = a.n - as;
    std::memmove(a.p + ao, a.p + as, size_t(an) * 8);
    for (int64_t i = 0; i < ao; ++i) a.p[i] = 0;
    for (int64_t i = ao + an; i < n; ++i) a.p[i] = 0;
    const int64_t bs = sbn4::algo::max<int64_t>(0, lo - b.e), bo = b.e + bs - lo, bc = b.n - bs;
    if (bc > 0) {
        const limb cy = core::add_n(a.p + bo, a.p + bo, b.p + bs, size_t(bc));
        if (cy) core::add_1(a.p + bo + bc, size_t(n - bo - bc), cy);
    }
    a.n = n, a.e = lo;
    trim(a);
    cut_to(a, c.cut);
}
void vadd(ctx &c, val &dst, const val &a, const val &b, int64_t room) noexcept {
    if (!a.n || !b.n) {
        const val &s = a.n ? a : b;
        std::memmove(dst.p, s.p, size_t(s.n) * 8);
        dst.n = s.n, dst.e = s.e;
        return;
    }
    const int64_t top = sbn4::algo::max(a.e + a.n, b.e + b.n), lo = sbn4::algo::max(sbn4::algo::min(a.e, b.e), top - c.cut - 1);
    const int64_t n = top - lo + 1;
    SBN4_CHECKED_INVARIANT(n <= room, "fp exp: a sum within its room");
    // dst = x's limbs from lo (x: the operand reaching top), then + y's from lo, the carry up to dst's spare top limb
    const bool ax = a.e + a.n >= b.e + b.n;
    const val &x = ax ? a : b, &y = ax ? b : a;
    const int64_t xs = sbn4::algo::max<int64_t>(0, lo - x.e), xo = x.e + xs - lo;
    for (int64_t i = 0; i < xo; ++i) dst.p[i] = 0;
    std::memcpy(dst.p + xo, x.p + xs, size_t(x.n - xs) * 8);
    dst.p[n - 1] = 0;
    const int64_t ys = sbn4::algo::max<int64_t>(0, lo - y.e), yo = y.e + ys - lo, yc = y.n - ys;
    if (yc > 0) {
        const limb cy = core::add_n(dst.p + yo, dst.p + yo, y.p + ys, size_t(yc));
        if (cy) core::add_1(dst.p + yo + yc, size_t(n - yo - yc), cy);
    }
    dst.n = n, dst.e = lo;
    trim(dst);
    cut_to(dst, c.cut);
}
bool vdiff(ctx &c, val &dst, const val &a, const val &b) noexcept {
    const int64_t top = sbn4::algo::max(a.e + a.n, b.e + b.n), lo = sbn4::algo::max(sbn4::algo::min(a.e, b.e), top - c.cut - 1);
    const int64_t n = top - lo;
    auto at = [](const val &v, int64_t p) -> limb {
        const int64_t i = p - v.e;
        return i >= 0 && i < v.n ? v.p[i] : 0;
    };
    unsigned long long br = 0;
    for (int64_t i = 0; i < n; ++i) dst.p[i] = __builtin_subcll(at(a, lo + i), at(b, lo + i), br, &br);
    const bool neg = br;
    if (neg) xp::negate_window(dst.p, n);
    dst.n = n, dst.e = lo;
    trim(dst);
    cut_to(dst, c.cut);
    return neg;
}
void fix_add(limb *a, int64_t n, int64_t at, const limb *v, int64_t nv, bool neg) noexcept {
    if (nv <= 0) return;
    const limb cy = neg ? core::sub_n(a + at, a + at, v, size_t(nv)) : core::add_n(a + at, a + at, v, size_t(nv));
    if (cy && at + nv < n) {
        if (neg) core::sub_1(a + at + nv, size_t(n - at - nv), 1);
        else core::add_1(a + at + nv, size_t(n - at - nv), 1);
    }
}
bool is_leaf(const bctx &B, uint64_t n) noexcept {   // (the leaf's integers within cap + 80 limbs)
    const int64_t L = B.u.n;
    return L <= LEAF_L && n <= leaf_len(L) && int64_t(n) * (limbs_of_bits(B.sb) + L + 1) + 16 <= leaf_limbs(B.c->g) - 16;
}
limb *powers(ctx &c, const val &u, uint64_t N, val *pw) noexcept {
    limb *a = c.b.ar;
    const int64_t L = u.n;
    pw[0] = val{a, L, 0};
    std::memcpy(a, u.p, size_t(L) * 8);
    a += sbn4::algo::min(c.g.cap + 1, L + 1);
    for (int np = 1; (uint64_t(1) << np) < N; ++np) {
        // lean (docs/proofs/fp-exp.md 26): the entries over half the cap are not kept; a merge squares the last kept
        // one up to its entry (the same squares, the same cuts)
        if (c.serial && (int64_t(1) << np) * L + 1 > c.g.cap / 2) {
            for (; (uint64_t(1) << np) < N; ++np) pw[np] = val{nullptr, 0, 0};
            break;
        }
        pw[np] = val{a, 0, 0};
        vmul(c, pw[np], pw[np - 1], pw[np - 1]);
        a += sbn4::algo::min(c.g.cap + 1, (int64_t(1) << np) * L + 1);
    }
    SBN4_CHECKED_INVARIANT(a <= c.b.ar + c.g.arena, "fp exp: the power table within the arena");
    return a;
}

namespace {

// The real ring (exp, log): T one value; a chunk's factor num / den into an acc (u, d), a swapped chunk the other way
struct real_ring {
    using T = val;
    static constexpr int NT = 1, NW = 2, NW_TAIL = 2, JMIN = 0;
    static constexpr bool LEAN_MERGE = true;
    static int64_t tl_extra(const bctx &B) noexcept { return 3 + B.tx; }
    static val rooms(limb *p, int64_t) noexcept { return val{p, 0, 0}; }
    template <class F>
    static val rooms(F &&take) noexcept { return val{take(), 0, 0}; }
    static val at(const bctx &B, int k) noexcept { return val{B.w[k], 0, 0}; }
    // [a, b), u of at most LEAF_L limbs: Horner in place, T_i = u (Q_(i+1) 2^(sb len) + T_(i+1)), Q_i = (i + 1) Q_(i+1)
    // (exact, then cut)
    static void leaf(bctx &B, val &Tv, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
        ctx &c = *B.c;
        limb *X = B.w[0], *Tp = B.w[1];
        const int64_t L = B.u.n;
        int64_t tn = 0, qn = 1;
        Q.p[0] = 1;
        uint64_t len = 0;
        limb qs[24];   // Q 2^r (Q of at most 32 factors below 2^25: 13 limbs)
        for (uint64_t i = b; i-- > a;) {
            const int64_t ob = B.sb * int64_t(len), o = ob >> 6;
            const unsigned r = unsigned(ob & 63);
            const int64_t qm = qn + (r ? 1 : 0), xn = sbn4::algo::max(tn, qm + o) + 1;
            SBN4_CHECKED_INVARIANT(xn + L <= leaf_limbs(c.g) && qn < qroom && qm <= 24, "fp exp: a leaf within its rooms");
            // T += Q 2^ob (xn limbs: one spare)
            for (int64_t j = tn; j < xn; ++j) Tp[j] = 0;
            const limb *qp = Q.p;
            if (r) {
                limb hi = 0;
                for (int64_t j = 0; j < qn; ++j) {
                    qs[j] = (Q.p[j] << r) | hi;
                    hi = Q.p[j] >> (64 - r);
                }
                qs[qn] = hi;
                qp = qs;
            }
            const limb cq = core::add_n(Tp + o, Tp + o, qp, size_t(qm));
            if (cq) core::add_1(Tp + o + qm, size_t(xn - o - qm), cq);
            int64_t nn = xn;
            while (nn && !Tp[nn - 1]) --nn;
            if (B.unit) {
            } else if (L == 1) {
                const limb hi = core::mul_1(Tp, Tp, size_t(nn), B.u.p[0]);
                if (hi) Tp[nn++] = hi;
            } else {
                core::mul_basecase(X, Tp, size_t(nn), B.u.p, size_t(L));
                std::swap(X, Tp);
                nn += L;
            }
            while (nn && !Tp[nn - 1]) --nn;
            tn = nn;
            const limb qh = core::mul_1(Q.p, Q.p, size_t(qn), limb(i + 1));
            if (qh) Q.p[qn++] = qh;
            ++len;
        }
        // T into its room (cut)
        const int64_t d = tn > c.cut ? tn - c.cut : 0;
        SBN4_CHECKED_INVARIANT(tn - d <= troom, "fp exp: a leaf's T within its room");
        std::memcpy(Tv.p, Tp + d, size_t(tn - d) * 8);
        Tv.n = tn - d, Tv.e = d;
        Q.n = qn, Q.e = 0;
        trim(Tv);
        cut_to(Q, c.cut);
    }
    static void single(bctx &B, val &Tv, val &Q, uint64_t a) noexcept {   // T = u, Q = a + 1
        std::memcpy(Tv.p, B.u.p, size_t(B.u.n) * 8);
        Tv.n = B.u.n, Tv.e = B.u.e;
        Q.p[0] = limb(a + 1), Q.n = 1, Q.e = 0;
    }
    // out = A + P: A = T_L Q_R 2^(sb nr), P = u^(2^i) T_R (e's series: T_R); out distinct from A and P (it may be T_R)
    static void merge(bctx &B, val &out, const val &TL, const val &TR, const val &QR, val &A, val &P, unsigned i, uint64_t,
                      uint64_t nr, int64_t troom) noexcept {
        ctx &c = *B.c;
        vmul(c, A, TL, QR);
        shift_up(A, B.sb * int64_t(nr));
        if (B.unit) {
            if (P.p != TR.p) {
                std::memcpy(P.p, TR.p, size_t(TR.n) * 8);
                P.n = TR.n, P.e = TR.e;
            }
        } else if (B.pw[i].p) {
            vmul(c, P, B.pw[i], TR);
        } else {   // (lean: u^(2^i) from the last kept entry by the table's squares, on the arena's top)
            unsigned j = i;
            while (!B.pw[j].p) --j;
            val t{B.top, B.pw[j].n, B.pw[j].e};
            SBN4_CHECKED_INVARIANT(B.top + c.g.cap + 1 <= B.end, "fp burst: a power on the arena's top within its bound");
            std::memcpy(t.p, B.pw[j].p, size_t(t.n) * 8);
            for (; j < i; ++j) vmul(c, t, t, t);
            vmul(c, P, t, TR);
        }
        vadd(c, out, A, P, troom);
    }
    // bs_rf's merge (lean): T = T_L Q_R 2^(sb n_R) + u^(2^i) T_R in T's rooms, which hold T_L: the first product's cut
    // written over it (vmul copies once the product is whole; T >= that sum's first term, so it fits), the second's left
    // in the slot's output room and added in place; the same values as merge's
    static void merge_rf(bctx &B, val &T, const val &TR, const val &QR, unsigned i, uint64_t nr, int64_t troom) noexcept {
        ctx &c = *B.c;
        vmul(c, T, T, QR);
        shift_up(T, B.sb * int64_t(nr));
        val P = TR;
        if (!B.unit) {
            if (B.pw[i].p) {
                P = vmul_view(c, B.pw[i], TR);
            } else {   // (u^(2^i) from the last kept entry by the table's squares, on the arena's top)
                unsigned j = i;
                while (!B.pw[j].p) --j;
                val t{B.top, B.pw[j].n, B.pw[j].e};
                SBN4_CHECKED_INVARIANT(B.top + c.g.cap + 1 <= B.end, "fp burst: a power on the arena's top within its bound");
                std::memcpy(t.p, B.pw[j].p, size_t(t.n) * 8);
                for (; j < i; ++j) vmul(c, t, t, t);
                P = vmul_view(c, t, TR);
            }
        }
        vadd_in(c, T, P, troom);
    }
    // the chunks in parts
    using cx = ctx;
    struct acc {
        val u, d;
    };
    static constexpr int NO = 2, NBUF = 3;   // (cn, cd, cs)
    static uint64_t merge_bytes(uint64_t, uint64_t) noexcept { return 0; }
    static ctx &base(ctx &c) noexcept { return c; }
    static acc take_acc(ctx &c) noexcept {
        val U{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0}, D{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0};
        return acc{U, D};
    }
    static void identity(acc &o) noexcept { o.u.p[0] = o.d.p[0] = 1, o.u.n = o.d.n = 1, o.u.e = o.d.e = 0; }
    static void fold(ctx &c, const cspec &s, acc &o, int) noexcept {
        if (s.ta) return run_task(c, *s.ta, o);
        chunk(c, s.u, s.sb, s.N, s.swap ? o.d : o.u, s.swap ? o.u : o.d, s.tx);
    }
    // a task (docs/design/fp-team-tree.md 3f) on c's ranks and buffers (a part's, or the run's): its factor into o.u.
    // e^n: e's series on the chunk buffers (its tree forks within the frame's room), the quotient's room taken here;
    // the series: on the run's buffers (s, sh, q, root, ws, y: no other run of the parts uses them)
    static void run_task(ctx &c, const task_args &a, acc &o) noexcept {
#ifdef EXP_FORK_TRACE
        const double t0 = fork_now();
#endif
        frame_scope scope(c.e->stack);
        ctx t = c;
        t.chunk_bytes = 0;
        if (a.kind == 1) {
            t.b.div = c.e->stack.take<limb>(size_t(c.g.cap + 8));
            val R;
            const status st = epow_value(t, a.Wd, a.n, R);
            SBN4_INVARIANT(st.ok(), "fp exp: e^n's division within its part's frame");
            vmul(c, o.u, o.u, R);
        } else {
            t.b.s = a.run.s, t.b.sh = a.run.sh, t.b.q = a.run.q, t.b.root = a.run.root, t.b.ws = a.run.ws, t.b.y = a.run.y;
            const status st = a.series(t, a.f, a.Wd, a.run.y);
            SBN4_INVARIANT(st.ok(), "fp exp: the rest's square root within its part's frame");
            val Y{a.run.y, a.Wd + 1, -a.Wd};
            trim(Y);
            vmul(c, o.u, o.u, Y);
        }
#ifdef EXP_FORK_TRACE
        {
            const unsigned w = c.e->team.t ? c.e->team.width : 1u;
            const double pred = task_time_real(c.g, *c.tu, a, w, c.rule.loaded, c.busy, !c.serial);
            std::fprintf(stderr, "task %s w %u ld %d serial %d: pred %.3f ms took %.3f ms\n", a.kind == 1 ? "e^n" : "rest", w,
                         int(c.rule.loaded), int(c.serial), pred / 1e6, (fork_now() - t0) / 1e6);
        }
#endif
    }
    // one chunk on c's ranks (c: a part's leaf buffers or the run's): its numerator, denominator into o (as chunk on
    // up = dn = 1), the power table's squares on the team
    static void team_one(ctx &c, const cspec &s, acc &o) noexcept {
        if (s.ta) {
            identity(o);
            return run_task(c, *s.ta, o);
        }
        val &up = s.swap ? o.d : o.u, &dn = s.swap ? o.u : o.d;
        val Tv{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};
        limb *ws[4] = {c.b.lx, c.b.lt, nullptr, nullptr};
        chunk_tq<real_ring, true>(c, ws, s.u, s.sb, s.N, s.tx, Tv, Q);
        vadd(c, up, Q, Tv);
        std::memcpy(dn.p, Q.p, size_t(Q.n) * 8);
        dn.n = Q.n, dn.e = Q.e;
    }
    static void merge_take(ctx &c) noexcept {
        if (!c.b.prod) c.b.prod = c.e->stack.take<limb>(size_t(2 * c.g.cap + 2));
    }
    static void combine(ctx &c, acc &o, acc &o0, acc &o1) noexcept {
        vmul(c, o.u, o0.u, o1.u);
        vmul(c, o.d, o0.d, o1.d);
    }
    static void apply(ctx &c, acc &o, acc &p) noexcept {
        vmul(c, o.u, o.u, p.u);
        vmul(c, o.d, o.d, p.d);
    }
    // leaf: a leaf part (its chunks one after the other on its ranks): lean's binary splitting (right first, the table's
    // top squared up at its merges, the merges in place: the same values) on lean's buffers (part_quote::bufs_leaf)
    static ctx fork_child(const ctx &pc, const exec &pe, pkind kind) noexcept {
        const bool leaf = kind == pkind::leaf, leafbufs = kind != pkind::split;
        const unsigned w = pe.team.t ? pe.team.width : 1u;
        ctx c = pc;
        c.e = &pe;
        c.rule = mul_rule{pc.tu, w, false, EXP_LOADED};   // (the other ranks busy: the loaded rule, bsplit.md 3.10)
        c.S = slot_of(size_t(pc.g.cap), size_t(pc.g.cap), c.rule);
        c.b = bufs{};
        if (leaf) {
            SBN4_INVARIANT(pc.g.arena_leaf > 0, "fp burst: a leaf part's arena");
            c.serial = true, c.g.lean = true, c.g.arena = pc.g.arena_leaf;
            c.chunk_bytes = 0;
        }
        c.arena_tail = false;
        if (leafbufs) {   // (a leaf, or one chunk: the chunks' own buffers, the arena and lx, lt last; else merge_take's
                          // after its children)
            c.b.prod = pe.stack.take<limb>(size_t(2 * pc.g.cap + 2));
            c.b.cn = pe.stack.take<limb>(size_t(pc.g.cap + 2));
            c.b.cd = pe.stack.take<limb>(size_t(pc.g.cap + 2));
            c.b.cs = pe.stack.take<limb>(size_t(pc.g.cap + 2));
            c.b.ar = pe.stack.take<limb>(size_t(c.g.arena));
            c.b.lx = pe.stack.take<limb>(size_t(leaf_limbs(c.g)));
            c.b.lt = pe.stack.take<limb>(size_t(leaf_limbs(c.g)));
            c.arena_tail = kind == pkind::one;
        }
        return c;
    }
};

}  // namespace

void chunk(ctx &c, const val &u, int64_t sb, uint64_t N, val &up, val &dn, int64_t tx) noexcept {
    val Tv{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};
    limb *ws[4] = {c.b.lx, c.b.lt, nullptr, nullptr};
    if (!c.serial && c.e->team.t && c.e->team.width >= 2) chunk_tq<real_ring, true>(c, ws, u, sb, N, tx, Tv, Q);
    else chunk_tq<real_ring, false>(c, ws, u, sb, N, tx, Tv, Q);
    val S{c.b.cs, 0, 0};
    vadd(c, S, Q, Tv);
    vmul(c, up, up, S);
    vmul(c, dn, dn, Q);
}

double chunk_cost(uint64_t N, int64_t sb, int64_t cap) noexcept {
    if (N <= 1) return 0.05;
    const double l2 = std::log2(double(N)), s = double(N) * (double(sb) + l2) / (64.0 * double(cap));
    double t = 0;
    for (int j = 0; j < int(std::ceil(l2)); ++j) t += sbn4::algo::min(std::ldexp(1.0, j), s);
    return (1 + 8.0 / double(sbn4::algo::max<int64_t>(sb, 1))) * t + 0.5;
}
uint64_t chunk_out(const geo &g) noexcept { return take_bytes(uint64_t(g.cap + 2) * 8); }
uint64_t chunks_frame(const geo &g, const tuning &tu, unsigned w, int64_t Dend, const task_args *const *ta, int nta,
                      int *tie_k) noexcept {
    return chunks_frame<real_ring>(g, tu, w, Dend, TEAM_SPLIT, nsplit(TEAM_SPLIT), NFOLD, NFOLD_EXTRA, ta, nta, tie_k);
}
int bound_specs(int64_t Wd, int64_t Dend, const int *sp, int nsp, limb nf, int64_t tx_fold, cspec *cs) noexcept {
    int n = 0;
    top_pieces(~limb(0), nf, 0, sp, nsp, [&](limb u, int64_t sb, int64_t db, bool folded) {
        cs[n] = cspec{u, val{}, sb, terms_bits(db, Wd), folded ? tx_fold : 0, 0, false}, ++n;
    });
    for (int64_t D = 1, L = 1; D < Wd && D < Dend && n < CHUNK_SPECS; D += L, L = D) {
        if (D + L > Wd) L = Wd - D;
        cs[n] = cspec{0, val{nullptr, L, 0}, 64 * (D + L), terms_for(D, Wd), 0, 0, false}, ++n;
    }
    for (int i = 0; i < n; ++i)
        if (!cs[i].u.n) cs[i].u = val{&cs[i].w, 1, 0};
    return n;
}

int part_groups(const double *wt, int n, unsigned w, pgroup *g) noexcept {
    double total = 0;
    for (int i = 0; i < n; ++i) total += wt[i];
    auto fit = [&](double T, pgroup *out) -> int {   // the groups within T, or -1
        int k = 0;
        unsigned used = 0;
        for (int i = 0; i < n; ++i) {
            if (wt[i] > T) {
                unsigned r = 2;
                while (r <= w && par_time(wt[i], r) > T) ++r;
                if (r > w) return -1;
                out[k].load = wt[i], out[k].r = r, out[k].n = 1, out[k].at[0] = i, ++k;
                used += r;
                continue;
            }
            int b = -1;
            for (int j = 0; j < k && b < 0; ++j)
                if (out[j].r == 1 && out[j].load + wt[i] <= T) b = j;
            if (b < 0) {
                b = k++;
                out[b].load = 0, out[b].r = 1, out[b].n = 0;
                ++used;
            }
            out[b].load += wt[i], out[b].at[out[b].n++] = i;
        }
        return used <= w ? k : -1;
    };
    double lo = total / double(w), hi = total;
    for (int it = 0; it < 40 && hi - lo > 1e-6 * hi; ++it) {
        const double mid = 0.5 * (lo + hi);
        (fit(mid, g) >= 0 ? hi : lo) = mid;
    }
    int k = fit(hi, g);
    SBN4_INVARIANT(k >= 1, "fp exp: the parts' allocation fits");
    unsigned used = 0;
    for (int j = 0; j < k; ++j) used += g[j].r;
    for (; used < w; ++used) {   // (the slowest group gains a rank)
        int s = 0;
        for (int j = 1; j < k; ++j)
            if (par_time(g[j].load, g[j].r) > par_time(g[s].load, g[s].r)) s = j;
        if (g[s].n == 1) {
            ++g[s].r;
            continue;
        }
        pgroup a = g[s], &b = g[k++];   // (split in two by cost, the heaviest first)
        g[s].load = 0, g[s].n = 0, b.load = 0, b.r = 1, b.n = 0;
        for (int i = 0; i < a.n; ++i) {
            pgroup &d = g[s].load <= b.load ? g[s] : b;
            d.load += wt[a.at[i]], d.at[d.n++] = a.at[i];
        }
    }
    return k;
}
int chunk_split(cspec *cs, int n, unsigned w, unsigned &w0) noexcept {
    int ord[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) ord[i] = i;
    sbn4::algo::stable_sort(ord, ord + n, [&](int a, int b) { return cs[a].wt > cs[b].wt; });
    double wt[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) wt[i] = cs[ord[i]].wt;
    pgroup g[CHUNK_SPECS];
    const int k = part_groups(wt, n, w, g);
    SBN4_INVARIANT(k >= 2, "fp exp: two groups of chunks at least");
    int gi[CHUNK_SPECS];
    for (int j = 0; j < k; ++j) gi[j] = j;
    sbn4::algo::stable_sort(gi, gi + k, [&](int a, int b) { return g[a].r > g[b].r; });
    bool in0[CHUNK_SPECS];
    unsigned r[2] = {0, 0};
    int n0 = 0;
    for (int j = 0; j < k; ++j) {
        const pgroup &q = g[gi[j]];
        const int s = r[0] <= r[1] ? 0 : 1;
        r[s] += q.r;
        for (int i = 0; i < q.n; ++i) in0[ord[q.at[i]]] = s == 0;
        if (s == 0) n0 += q.n;
    }
    w0 = r[0];
    cspec tmp[CHUNK_SPECS];
    bool word[CHUNK_SPECS];   // (a word chunk's u is its own limb w: re-pointed after the move; a bound family's deeper
    int a = 0, b = n0;        //  chunk has no limbs, u.p null)
    for (int i = 0; i < n; ++i) {
        const int at = in0[i] ? a++ : b++;
        tmp[at] = cs[i];
        word[at] = cs[i].u.p == &cs[i].w;
    }
    for (int i = 0; i < n; ++i) {
        cs[i] = tmp[i];
        if (word[i]) cs[i].u.p = &cs[i].w;
    }
    return n0;
}
void run_chunks(ctx &c, cspec *cs, int n, val &up, val &dn, int64_t Dend, const task_args *const *ta, const task_args *const *tb,
                int nta) noexcept {
    real_ring::acc o{up, dn};
    cspec bf[CHUNK_SPECS];
    const bool team = !c.serial && c.e->team.t && c.e->team.width >= 2 && c.g.Wd >= EXP_CHUNKS_PAR_MIN;
    int nbf = team ? bound_specs(c.g.Wd, Dend, TEAM_SPLIT, nsplit(TEAM_SPLIT), NFOLD, NFOLD_EXTRA, bf) : 0;
    if (nta) {   // (the tasks after the chunks, at the same positions in the run's list as in the bound family's)
        cspec run[CHUNK_SPECS];
        const int at = team ? sbn4::algo::max(n, nbf) : n;
        for (int i = 0; i < at; ++i) {
            run[i] = i < n ? cs[i] : cspec{};   // (N 0: a position the run's chunks do not reach)
            if (i < n && cs[i].u.p == &cs[i].w) run[i].u.p = &run[i].w;
        }
        const int nr = add_tasks(run, at, ta, nta);
        const int nbc = nbf;
        if (team) nbf = add_tasks(bf, nbf, tb, nta);   // (the bound family's: the quote's task arguments, its plan)
        bool apart = false;
        run_chunks<real_ring>(c, run, nr, o, team ? bf : nullptr, nbf, &apart);
        if (apart) {   // (the tasks apart: the chunks by the order without tasks, then the tasks on all ranks)
            run_chunks<real_ring>(c, cs, n, o, team ? bf : nullptr, nbc);
            for (int t = 0; t < nta; ++t) real_ring::fold(c, cspec{0, val{}, 0, 1, 0, 0, false, 0, ta[t]}, o, 0);
        }
    } else {
        run_chunks<real_ring>(c, cs, n, o, team ? bf : nullptr, nbf);
    }
    up = o.u, dn = o.d;
}
int64_t burst_specs(limb *f, int64_t Wd, limb nf, int64_t D0, int J, int64_t Dend, const int *sp, int nsp, int64_t tx_fold,
                    bool swap, int64_t cap, cspec *cs, int &n, int64_t &z0) noexcept {
    if (nf) D0 = 0;
    const int n0 = n;
    int64_t D = D0, L = D0 > 0 ? D0 : 1;
    z0 = Wd;
    for (int jc = 0; D < Wd && D < Dend && jc < J; ++jc) {
        if (D + L > Wd) L = Wd - D;
        if (D == 0) {
            top_pieces(f[Wd - 1], nf, 0, sp, nsp, [&](limb u, int64_t sb, int64_t db, bool folded) {
                const uint64_t N = terms_bits(db, Wd);
                cs[n] = cspec{u, {}, sb, N, folded ? tx_fold : 0, chunk_cost(N, sb, cap), swap}, ++n;
            });
        } else {
            val u{f + (Wd - D - L), L, 0};
            trim(u);
            if (u.n) cs[n] = cspec{0, u, 64 * (D + L), terms_for(D, Wd), 0, chunk_cost(terms_for(D, Wd), 64 * (D + L), cap), swap}, ++n;
        }
        z0 = Wd - D - L;
        D += L, L = D;
    }
    for (int i = n0; i < n; ++i)
        if (!cs[i].u.p) cs[i].u = val{&cs[i].w, 1, 0};
    return D;
}
int chunk_specs_max(int64_t Wd) noexcept { return 6 + bitw(uint64_t(Wd)) + 1; }
void econst(ctx &c, int64_t Wd, val &num, val &den) noexcept {
    const uint64_t N = terms_for(0, Wd);
    limb one = 1;
    bctx B{&c, val{&one, 1, 0}, 0, true, N, nullptr, c.b.ar, c.b.ar + c.g.arena, 0, {c.b.lx, c.b.lt, nullptr, nullptr}};
    val T{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};   // (sb = 0)
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
#ifdef EXP_FORK_TRACE
    const bool team = !c.serial && w >= 2 && !std::getenv("EXP_ECONST_SERIAL");
#else
    const bool team = !c.serial && w >= 2;
#endif
    if (team) {   // (its tree's choices as a chunk's, docs/design/fp-team-tree.md 3d: no table; forks within the room)
        tcost<real_ring> C{c.tu, shape_of<real_ring>(B), {}, 0, c.busy};
        slot_store<128> sm;
        sm.parent = static_cast<const slot_memo *>(c.slots);
        const tframe<real_ring> F{C.s, c.tu, &sm};
        tplan P;
        const uint64_t room = c.e->stack.room(64);
        int root = tree_plan<real_ring>(C, F, N, w, EXP_TREE_LW, true, c.rule.loaded, P, room);
        if (P.n[root].dyn > room) {
            P = tplan{};
            root = tree_plan<real_ring>(C, F, N, w, EXP_TREE_LW, false, c.rule.loaded, P);
        }
        (void)F.stack_p2(1);   // (its lazy table filled before the forked parts read it at once)
        bs_team<real_ring>(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2, P, F, root);
    } else {
        bs<real_ring>(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    }
    num = val{c.b.cs, 0, 0};
    vadd(c, num, Q, T);
    den = Q;
}
// lean: the division runs where the chunks' region was (no chunk value lives across it: e's numerator and denominator
// and the quotient are outside it), then the region is taken again at the same place
struct release_chunks {
    ctx &c;
    explicit release_chunks(ctx &cc) noexcept : c(cc) {
        if (!c.chunk_bytes) return;
        SBN4_CHECKED_INVARIANT(c.e->stack.used() == size_t(reinterpret_cast<uint8_t *>(c.b.prod) - c.e->stack.base()) +
                                                       c.chunk_bytes,
                               "fp exp: the chunks' region is the frame's last take at a division");
        c.e->stack.rewind(c.chunk_at);
    }
    ~release_chunks() {
        if (!c.chunk_bytes) return;
        void *p = c.e->stack.take(size_t(c.chunk_bytes), 64);
        SBN4_INVARIANT(p == c.b.prod, "fp exp: the chunks' region taken again at its place");
        (void)p;
    }
};
status divide(ctx &c, fxr &rq, const val &A, val &Bd, int64_t kq, int64_t kq_plan) noexcept {
    if (kq <= 0 || !A.n) {
        rq = fxr{0, 0};
        return ok_status();
    }
    const release_chunks rel(c);
    const fx a{A.p, A.e + A.n, uint64_t(A.n)};
    const int64_t be = Bd.e + Bd.n;
    status st = fp_div_call(*c.e, rq, c.b.div, a, fx{Bd.p, be, uint64_t(Bd.n)}, 64 * (a.e - be + 1 - kq) + 2, *c.tu);
    if (st.c != code::insufficient) return st;   // (a failed call took nothing and wrote nothing)
    SBN4_INVARIANT(kq <= kq_plan, "fp exp: a quotient within the plan's");
    if (Bd.n < c.g.cap) {
        const int64_t d = c.g.cap - Bd.n;
        std::memmove(Bd.p + d, Bd.p, size_t(Bd.n) * 8);
        for (int64_t i = 0; i < d; ++i) Bd.p[i] = 0;
        Bd.n = c.g.cap, Bd.e -= d;
    }
    return fp_div_call(*c.e, rq, c.b.div, a, fx{Bd.p, be, uint64_t(Bd.n)}, 64 * (a.e - be + 1 - kq_plan) + 2, *c.tu);
}
double task_time_real(const geo &g, const tuning &tu, const task_args &a, unsigned w, bool ld, unsigned busy, bool forks) noexcept {
    slot_store<128> sm;
    p2pool pool{};
    double ser = 0;
    uint64_t dyn = 0;
    return task_time<real_ring>(g, tu, a, w, ld, busy, forks ? &sm : nullptr, &pool, 99, ser, dyn);
}
status epow(ctx &c, int64_t Wd, limb n, val &up) noexcept {
    val R;
    const status st = epow_value(c, Wd, n, R);
    if (!st.ok()) return st;
    vmul(c, up, up, R);
    return ok_status();
}
status epow_value(ctx &c, int64_t Wd, limb n, val &R) noexcept {
    val en, ed;
#ifdef EXP_FORK_TRACE
    const double e0 = fork_now();
#endif
    econst(c, Wd, en, ed);
#ifdef EXP_FORK_TRACE
    const double e1 = fork_now();
#endif
    fxr re;
    const status st = divide(c, re, en, ed, c.cut + 1, c.g.cap + 1);
    if (!st.ok()) return st;
#ifdef EXP_FORK_TRACE
    std::fprintf(stderr, "  econst %.3f ms, its division %.3f ms\n", (e1 - e0) / 1e6, (fork_now() - e1) / 1e6);
#endif
    const int64_t ne = fp::len(re.ns);
    val E{c.b.cn, ne, re.e - ne};
    R = val{c.b.cs, ne, re.e - ne};
    std::memcpy(E.p, c.b.div, size_t(ne) * 8);
    std::memcpy(R.p, c.b.div, size_t(ne) * 8);
    cut_to(E, c.cut);
    cut_to(R, c.cut);
    for (int b = 62 - __builtin_clzll(n); b >= 0; --b) {
        vmul(c, R, R, R);
        if (n >> b & 1) vmul(c, R, R, E);
    }
    return ok_status();
}

}  // namespace sbn4::plan::fparts
