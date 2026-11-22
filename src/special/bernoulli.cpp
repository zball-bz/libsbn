// SPDX-License-Identifier: LGPL-3.0-or-later
// Bernoulli numbers by the zeta series run backwards (special/bernoulli.hpp; docs/proofs/bernoulli.md).
#include "special/bernoulli.hpp"
#include "common/check.hpp"
#include "common/frame.hpp"
#include "core/div_short.hpp"
#include "core/word.hpp"
#include "nt/word.hpp"
#include "plan/div.hpp"
#include "plan/mul.hpp"
#include "series/constant.hpp"
#include "team/team.hpp"
#include "common/algo.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <new>

namespace sbn4::special {

namespace {

using core::limb;

// B_0, B_2 .. B_34
constexpr unsigned small_top = 34;
constexpr uint64_t small_num[18] = {1u,          1u,          1u,          1u,          1u,          5u,
                                    691u,        7u,          3617u,       43867u,      174611u,     854513u,
                                    236364091u,  8553103u,    23749461029u, 8615841276005u, 7709321041217u, 2577687858367u};
constexpr uint64_t small_den[18] = {1, 6, 30, 42, 30, 66, 2730, 6, 510, 798, 330, 138, 2730, 6, 870, 14322, 510, 6};

constexpr int guard_bits = 96;          // the fixed point's bits beyond N_n's (docs/proofs/bernoulli.md 3)
constexpr unsigned reduce_every = 16;   // steps between limb reductions
constexpr size_t take_slack = 8;        // limbs after every take (the product kernels' tail loads)

// log2 D_n and D_n's limbs: the primes p with p - 1 | n (von Staudt–Clausen)
template <class F> void den_primes(uint64_t n, F &&f) noexcept {
    for (uint64_t d = 1; d * d <= n; ++d)
        if (n % d == 0) {
            if (nt::is_prime(d + 1)) f(d + 1);
            if (d * d != n && nt::is_prime(n / d + 1)) f(n / d + 1);
        }
}
double log2_den(uint64_t n) noexcept {
    double s = 0;
    den_primes(n, [&](uint64_t p) { s += std::log2(double(p)); });
    return s;
}
size_t den_cap(uint64_t n) noexcept { return size_t(log2_den(n) / 64) + 2; }
size_t den_limbs(uint64_t n, limb *out) noexcept {
    size_t k = 1;
    out[0] = 1;
    den_primes(n, [&](uint64_t p) {
        const limb c = core::mul_1(out, out, k, p);
        if (c) out[k++] = c;
    });
    return k;
}
// An upper bound of log2 |N_n| for even n >= 36: log2(2 n! D_n / (2 pi)^n) + log2 zeta(n) (< 1e-10) plus a margin for
// the double evaluation (relative 1e-12 of about n log2 n, under 1 bit to n = 2^20)
double num_bits(uint64_t n) noexcept {
    const double ln2 = 0.69314718055994530942, l2pi = 1.83787706640934548356;
    int sg = 0;   // (lgamma_r: lgamma writes signgam, a data race on the ranks)
    return (::lgamma_r(double(n) + 1, &sg) - double(n) * l2pi) / ln2 + 1 + log2_den(n) + 2;
}
size_t num_cap(uint64_t n) noexcept { return n <= small_top ? 1 : size_t(num_bits(n) / 64) + 2; }
double block_dmax(uint64_t top, uint64_t bottom) noexcept {
    double d = 0;
    for (uint64_t n = bottom; n <= top; n += 2) d = sbn4::algo::max(d, log2_den(n));
    return d;
}
// The block's bounds use D's largest log2 over the block (dmax) for every n: a reduction or a dropped power at an n with a
// small D must not leave too few bits for a later n of the block with a large one (D_n jumps by 100-200 bits at highly
// composite n below 2^15)
double need_b(uint64_t n, double dmax) noexcept { return num_bits(n) - log2_den(n) + dmax; }
size_t limbs_b(uint64_t n, double dmax) noexcept { return size_t((need_b(n, dmax) + guard_bits) / 64) + 2; }
// the largest odd j kept from n down (the tail sum_{odd j > J} j^-n <= (J+2)^-n (1 + (J+2) / (2 (n - 1))) below
// 2^-(N_n's bits + guard); docs/proofs/bernoulli.md 2)
double tail_log2(uint64_t n, uint64_t J) noexcept {
    return -double(n) * std::log2(double(J + 2)) + std::log2(1 + double(J + 2) / (2.0 * double(n - 1)));
}
uint64_t j_for(uint64_t n, double dmax) noexcept {
    const double b = need_b(n, dmax) + guard_bits;
    uint64_t J = 3;
    while (tail_log2(n, J) >= -b) J += 2;
    return J;
}
// P_j's limbs at most over the block [bottom, top]: 2^F j^-n has F - n log2 j bits. F follows limbs_b(n) with a lag
// of up to reduce_every steps (32 in n) and a staircase of 64 bits; limbs_b's smooth part is convex in n (num_bits less
// log2 D_n is), D_n's jumps at most dmax: so the larger of the two ends of the smooth bound plus the lag's 32 log2 j bits
// and two limbs
size_t pow_cap(uint64_t j, uint64_t top, uint64_t bottom, double dmax) noexcept {
    auto at = [&](uint64_t n) {
        const double F = 64.0 * double(size_t((num_bits(n) - log2_den(n) + dmax + guard_bits) / 64) + 2);
        return F - double(n) * std::log2(double(j));
    };
    const double b = sbn4::algo::max(at(top), at(bottom)) + 2.0 * reduce_every * std::log2(double(j)) + 128;
    return b <= 0 ? 2 : size_t(b / 64) + 3;
}
// the blocks' tops (descending, top[0] = hi, top[blocks] = the first n below): equal cost, cost(n) ~ n^2 log2 n
void block_tops(uint64_t lo, uint64_t hi, unsigned blocks, uint64_t *top) noexcept {
    auto cost = [](uint64_t n) { const double x = double(n); return x * x * x * std::log2(x + 2) / 3; };   // ~ sum to n
    const double c0 = cost(lo), c1 = cost(hi);
    top[0] = hi;
    for (unsigned b = 1; b < blocks; ++b) {
        const double target = c1 - (c1 - c0) * double(b) / double(blocks);
        uint64_t a = lo, z = top[b - 1];   // largest even n with cost(n) <= target
        while (a + 2 < z) {
            uint64_t m = (a + z) / 2 & ~uint64_t(1);
            if (m <= a) m = a + 2;
            if (cost(m) <= target) a = m;
            else z = m;
        }
        top[b] = sbn4::algo::min(a, top[b - 1] - 2);
    }
    top[blocks] = lo - 2;
}
unsigned blocks_for(uint64_t lo, uint64_t hi, unsigned threads) noexcept {
    const uint64_t count = (hi - lo) / 2 + 1;
    const unsigned want = threads <= 1 ? 1 : 4 * threads;
    return unsigned(sbn4::algo::max<uint64_t>(1, sbn4::algo::min<uint64_t>(want, count / 16)));
}

// The run and its meter (the same takes and the same product and division shapes in the same order; the shapes are
// fixed by the block, operands padded with zero limbs, so the meter's high-water mark is the run's; docs/design/
// partitions.md 6b's method)
template <bool M> struct ctx;
template <> struct ctx<false> {
    const exec &e;
    limb *take(size_t n) noexcept { return e.stack.take<limb>(n + take_slack); }
    frame::mark save() const noexcept { return e.stack.save(); }
    void rewind(frame::mark m) noexcept { e.stack.rewind(m); }
    // r[0 .. an + bn) = a b, an >= bn
    void mul(limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square = false) noexcept {
        plan::mul_plan p;
        const status s = plan::mul_query(an, bn, square, plan::mul_limits{}, p);
        SBN4_REQUIRE(s.ok() && an >= bn, "bernoulli: a planned product");
        (void)s;
        plan::mul_execute(p, exec{e.stack}, r, a, square ? a : b);
    }
    // q[0 .. an - bn + 1) = floor(a / b), the top limbs of a and b nonzero
    void div(limb *q, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
        plan::div_plan p;
        const status s = plan::div_query(an, bn, plan::residue_want::quotient, plan::mul_limits{}, p);
        SBN4_REQUIRE(s.ok() && a[an - 1] && b[bn - 1], "bernoulli: a planned division");
        (void)s;
        plan::div_execute(p, exec{e.stack}, q, nullptr, a, b);
    }
};
template <> struct ctx<true> {
    uint64_t used = 0, peak = 0;
    bool failed = false;
    struct mark_t {
        uint64_t used;
    };
    limb *take(size_t n) noexcept {
        used += uint64_t(n + take_slack) * 8 + 63;
        peak = sbn4::algo::max(peak, used);
        return nullptr;
    }
    mark_t save() const noexcept { return {used}; }
    void rewind(mark_t m) noexcept { used = m.used; }
    void sub(uint64_t bytes) noexcept { peak = sbn4::algo::max(peak, used + bytes); }
    void mul(limb *, const limb *, size_t an, const limb *, size_t bn, bool square = false) noexcept {
        plan::mul_plan p;
        if (an >= bn && plan::mul_query(an, bn, square, plan::mul_limits{}, p).ok()) sub(p.frame_bytes);
        else failed = true;
    }
    void div(limb *, const limb *, size_t an, const limb *, size_t bn) noexcept {
        plan::div_plan p;
        if (plan::div_query(an, bn, plan::residue_want::quotient, plan::mul_limits{}, p).ok()) sub(p.frame_bytes);
        else failed = true;
    }
};

size_t norm(const limb *a, size_t n) noexcept {
    while (n && !a[n - 1]) --n;
    return n;
}

// A mantissa of exactly L limbs, its top limb nonzero: m[0 .. L) 2^e
struct mant {
    limb *m;
    int64_t e;
};
// a[0 .. an) 2^e into x as exactly L limbs (truncated below, or zero limbs added below); a may be x.m
void fit(mant &x, const limb *a, size_t an, int64_t e, size_t L) noexcept {
    an = norm(a, an);
    SBN4_REQUIRE(an > 0, "bernoulli: a nonzero mantissa");
    if (an >= L) {
        std::memmove(x.m, a + (an - L), L * 8);
        x.e = e + 64 * int64_t(an - L);
    } else {
        std::memmove(x.m + (L - an), a, an * 8);
        std::memset(x.m, 0, (L - an) * 8);
        x.e = e - 64 * int64_t(L - an);
    }
}

// Bits of prod (lo, hi]: an upper bound (lgamma, plus a margin), and the limbs every product of the tree is given
double fact_bits(uint64_t lo, uint64_t hi) noexcept {
    int sa = 0, sb = 0;
    return (::lgamma_r(double(hi) + 1, &sa) - ::lgamma_r(double(lo) + 1, &sb)) / 0.69314718055994530942 + 2;
}
size_t fact_cap(uint64_t lo, uint64_t hi) noexcept {
    if (hi - lo <= 32) return size_t(fact_bits(lo, hi) / 64) + 2;
    const uint64_t m = lo + (hi - lo) / 2;
    return fact_cap(lo, m) + fact_cap(m, hi);
}
// r[0 .. fact_cap(lo, hi)) = prod (lo, hi] (zero limbs on top)
template <bool M> void factorial(ctx<M> &c, limb *r, uint64_t lo, uint64_t hi) noexcept {
    const size_t cap = fact_cap(lo, hi);
    if (hi - lo <= 32) {
        if constexpr (!M) {
            size_t n = 1;
            std::memset(r, 0, cap * 8);
            r[0] = 1;
            for (uint64_t k = lo + 1; k <= hi; ++k) {
                const limb cy = core::mul_1(r, r, n, k);
                if (cy) r[n++] = cy;
            }
            SBN4_REQUIRE(n <= cap, "bernoulli: a factorial leaf within its bound");
        }
        return;
    }
    const uint64_t m = lo + (hi - lo) / 2;
    const size_t ca = fact_cap(lo, m), cb = fact_cap(m, hi);
    const auto mk = c.save();
    limb *a = c.take(ca), *b = c.take(cb);
    factorial(c, a, lo, m);
    factorial(c, b, m, hi);
    if (ca >= cb) c.mul(r, a, ca, b, cb);
    else c.mul(r, b, cb, a, ca);
    c.rewind(mk);
}

// The fused step for one power: P = P j^2 (len limbs, room for one more), S += P; returns P's new length
size_t step_power(limb *P, size_t len, limb j2, limb *S, size_t sn) noexcept {
    limb cmul = 0, cadd = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned __int128 t = (unsigned __int128)P[i] * j2 + cmul;
        const limb v = limb(t);
        cmul = limb(t >> 64);
        P[i] = v;
        const unsigned __int128 s = (unsigned __int128)S[i] + v + cadd;
        S[i] = limb(s);
        cadd = limb(s >> 64);
    }
    if (cmul) {
        P[len] = cmul;
        const unsigned __int128 s = (unsigned __int128)S[len] + cmul + cadd;
        S[len] = limb(s);
        cadd = limb(s >> 64);
        ++len;
    }
    for (size_t i = len; cadd && i < sn; ++i) cadd = ++S[i] == 0;
    return len;
}

struct block_out {
    const bernoulli_plan *P;
    bernoulli_entry *entry;
    limb *limbs;
    const limb *pi;   // pi = pi[0 .. pi_n) 2^pi_e
    size_t pi_n;
    int64_t pi_e;
};

// smallest prime factor of an odd j
uint64_t spf(uint64_t j) noexcept {
    for (uint64_t d = 3; d * d <= j; d += 2)
        if (j % d == 0) return d;
    return j;
}
// P_j's limbs at the block's top (an upper bound: 2^F j^-top has F - top log2 j bits)
size_t top_len(uint64_t j, uint64_t top, int64_t F) noexcept {
    const double b = double(F) - double(top) * std::log2(double(j));
    return b <= 0 ? 0 : size_t(b / 64) + 2;
}

// One block: even n from top down to (and including) bottom. The meter takes the block's first step only (every later
// step takes no more: the limbs only shrink). false: a tracked error reached its bound (integrity).
template <bool M> bool run_block(ctx<M> &c, const block_out &o, uint64_t top, uint64_t bottom) noexcept {
    const auto m0 = c.save();
    const double dmax = block_dmax(top, bottom);   // D's largest log2 over the block
    size_t L = limbs_b(top, dmax);
    int64_t F = 64 * int64_t(L);
    uint64_t J = j_for(top, dmax);
    const size_t np = size_t((J - 1) / 2);   // odd j = 3 .. J at index (j - 3) / 2
    size_t total = 0;
    for (uint64_t j = 3; j <= J; j += 2) total += sbn4::algo::max(pow_cap(j, top, bottom, dmax), top_len(j, top, F) + 1);
    limb *pw = c.take(total);
    limb *meta = c.take((np * (2 * sizeof(size_t) + sizeof(double)) + 7) / 8);
    size_t *off = nullptr, *len = nullptr;
    double *lerr = nullptr;   // log2 of the power's error in units of 2^-F
    if constexpr (!M) {
        off = reinterpret_cast<size_t *>(meta);
        len = off + np;
        lerr = reinterpret_cast<double *>(len + np);
        size_t at = 0;
        for (uint64_t j = 3; j <= J; j += 2) {
            off[(j - 3) / 2] = at;
            at += sbn4::algo::max(pow_cap(j, top, bottom, dmax), top_len(j, top, F) + 1);
        }
    }
    size_t La = L + 1;   // the prefactor's and (2 pi)^2's limbs (L + 1 as L shrinks)
    limb *Am = c.take(La), *Tm = c.take(La);
    limb *S = c.take(L + 3);
    const size_t dcap = size_t(dmax / 64) + 2;
    limb *Dl = c.take(dcap);
    mant A{Am, 0}, T{Tm, 0};
    double aerr;   // A's error in units of its last limb (relative 2^-64 L at most)
    {   // T = (2 pi)^2; A = 2 top! / (2 pi)^top (docs/proofs/bernoulli.md 4)
        const auto mk = c.save();
        const size_t Lp = L + 2;   // 2 pi's limbs (one beyond A's: its error raised to the top-th power stays small)
        limb *tp = c.take(Lp), *t2 = c.take(2 * Lp), *Rm = c.take(Lp);
        mant tw{tp, 0}, R{Rm, 0};
        if constexpr (!M) {
            SBN4_REQUIRE(o.pi_n >= Lp, "bernoulli: pi's limbs");
            fit(tw, o.pi + (o.pi_n - Lp), Lp, o.pi_e + 64 * int64_t(o.pi_n - Lp) + 1, Lp);
        }
        c.mul(t2, tp, Lp, tp, Lp, true);
        if constexpr (!M) fit(T, t2, 2 * Lp, 2 * tw.e, La);
        // R = (2 pi)^top, left to right
        if constexpr (!M) std::memcpy(Rm, tp, Lp * 8), R.e = tw.e;
        int hb = 63 - __builtin_clzll(top);
        for (int b = hb - 1; b >= 0; --b) {
            c.mul(t2, Rm, Lp, Rm, Lp, true);
            if constexpr (!M) fit(R, t2, 2 * Lp, 2 * R.e, Lp);
            if ((top >> b) & 1) {
                c.mul(t2, Rm, Lp, tp, Lp);
                if constexpr (!M) fit(R, t2, 2 * Lp, R.e + tw.e, Lp);
            }
        }
        // top! to Lp limbs
        const size_t fc = fact_cap(0, top);
        limb *fa = c.take(fc);
        factorial(c, fa, 0, top);
        limb *Fm = c.take(Lp);
        mant Fx{Fm, 0};
        if constexpr (!M) fit(Fx, fa, fc, 0, Lp);
        // A = 2 Fx / R: q = floor(Fx B^(L + 2) / R)
        const size_t an = Lp + L + 2;
        limb *num = c.take(an), *q = c.take(an - Lp + 1);
        if constexpr (!M) {
            std::memset(num, 0, (L + 2) * 8);
            std::memcpy(num + L + 2, Fm, Lp * 8);
        }
        c.div(q, num, an, Rm, Lp);
        if constexpr (!M) fit(A, q, an - Lp + 1, Fx.e - 64 * int64_t(L + 2) - R.e + 1, La);
        // the error (units of A's last limb): top! and R truncated to Lp limbs and the division (each below 2^-64 of
        // a unit), R's 2 log2 top truncations, 2 pi's error raised to the top: top 2^-64 (L + 2) relative
        aerr = 4 + 2 * double(hb + 1) * std::exp2(-64.0) + double(top) * std::exp2(-64.0) + 2;
        c.rewind(mk);
    }
    {   // the powers at the top: primes p by (B^Lq / p)^top on Lq limbs, composites as P_a P_b / 2^F
        const auto mk = c.save();
        const size_t Lq0 = top_len(3, top, F) + 3;
        limb *rp = c.take(Lq0 + 1), *x = c.take(Lq0), *t2 = c.take(2 * Lq0), *pp = c.take(2 * (Lq0 + 2));
        for (uint64_t j = 3; j <= J; j += 2) {
            const size_t i = size_t((j - 3) / 2);
            const uint64_t p = spf(j);
            const size_t tl = top_len(j, top, F);
            if (!tl) {
                if constexpr (!M) len[i] = 0, lerr[i] = 0;
                continue;
            }
            if (p == j) {
                const size_t Lq = tl + 3;
                mant X{x, 0};
                if constexpr (!M) {
                    const limb one = 1, d = j;
                    limb r = 0;
                    core::div_short(rp, &r, &one, 1, Lq, &d, 1);   // floor(B^Lq / j): Lq + 1 limbs, the top zero
                    fit(X, rp, Lq + 1, -64 * int64_t(Lq), Lq);
                }
                limb *base = pp;   // 1/j on Lq limbs
                if constexpr (!M) std::memcpy(base, x, Lq * 8);
                const int64_t be = X.e;
                const int hb = 63 - __builtin_clzll(top);
                for (int b = hb - 1; b >= 0; --b) {
                    c.mul(t2, x, Lq, x, Lq, true);
                    if constexpr (!M) fit(X, t2, 2 * Lq, 2 * X.e, Lq);
                    if ((top >> b) & 1) {
                        c.mul(t2, x, Lq, base, Lq);
                        if constexpr (!M) fit(X, t2, 2 * Lq, X.e + be, Lq);
                    }
                }
                if constexpr (!M) {   // P_j = floor(X 2^F): X's limbs shifted by F + X.e bits (negative: right)
                    limb *P = pw + off[i];
                    const int64_t sh = F + X.e;
                    const size_t cap = tl + 1;
                    std::memset(P, 0, cap * 8);
                    if (sh >= 0) {
                        SBN4_REQUIRE(false, "bernoulli: j^-n below one");
                    } else {
                        const uint64_t q = uint64_t(-sh) / 64, b = uint64_t(-sh) % 64;
                        for (size_t k = 0; q + k < Lq && k < cap; ++k)
                            P[k] = (x[q + k] >> b) | ((b && q + k + 1 < Lq) ? x[q + k + 1] << (64 - b) : 0);
                    }
                    len[i] = norm(P, cap);
                    lerr[i] = 1;   // the floors and the mantissa's truncations: below 2 units (docs/proofs/bernoulli.md 2)
                }
            } else {
                const uint64_t q = j / p;
                const size_t ia = size_t((p - 3) / 2), ib = size_t((q - 3) / 2);
                const size_t la = top_len(p, top, F), lb = top_len(q, top, F);
                if (!la || !lb) {
                    if constexpr (!M) len[i] = 0, lerr[i] = 0;
                    continue;
                }
                // padded to la, lb limbs (zero limbs above the values)
                if constexpr (!M) {
                    for (size_t k = len[ia]; k < la; ++k) pw[off[ia] + k] = 0;
                    for (size_t k = len[ib]; k < lb; ++k) pw[off[ib] + k] = 0;
                }
                if (la >= lb) c.mul(pp, pw + (M ? 0 : off[ia]), la, pw + (M ? 0 : off[ib]), lb);
                else c.mul(pp, pw + (M ? 0 : off[ib]), lb, pw + (M ? 0 : off[ia]), la);
                if constexpr (!M) {
                    limb *P = pw + off[i];
                    const size_t pn = norm(pp, la + lb);
                    len[i] = pn > L ? pn - L : 0;
                    SBN4_REQUIRE(len[i] <= tl + 1, "bernoulli: a composite's power within its bound");
                    if (len[i]) std::memcpy(P, pp + L, len[i] * 8);
                    lerr[i] = std::log2(std::exp2(lerr[ia]) + std::exp2(lerr[ib]) + 1);
                }
            }
        }
        c.rewind(mk);
    }
    unsigned since = 0;
    bool first = true;
    size_t metered = 0;   // the meter: the L whose step shapes it took (each L once)
    for (uint64_t n = top;; n -= 2) {
        if (M && L == metered) {   // (shapes as metered at this L)
            if (n <= bottom) break;
            goto bookkeeping;
        }
        metered = L;
        {
        const auto mk = c.save();
        limb *S0 = c.take(L + 3);
        size_t shifts = 0;
        if constexpr (!M) {   // S = 2^F + sum P_j (after the first step the powers times j^2 in the same pass)
            std::memset(S, 0, (L + 3) * 8);
            S[L] = 1;
            for (uint64_t j = 3; j <= J; j += 2) {
                const size_t i = size_t((j - 3) / 2);
                if (first) {
                    if (len[i]) {
                        const limb cy = core::add_n(S, S, pw + off[i], len[i]);
                        if (cy) core::add_1(S + len[i], L + 3 - len[i], cy);
                    }
                } else {
                    if (len[i]) len[i] = step_power(pw + off[i], len[i], limb(j * j), S, L + 3);
                    SBN4_REQUIRE(i + 1 >= np || off[i] + len[i] <= off[i + 1], "bernoulli: a power within its room");
                    lerr[i] += 2 * std::log2(double(j));
                }
            }
            // zeta: S (1 - 2^-n)^-1 = S + S 2^-n + S 2^-2n + ... (each shifted term floored)
            const size_t sn = L + 3;
            std::memcpy(S0, S, sn * 8);
            for (uint64_t k = n; k < uint64_t(F) + 64; k += n) {
                const uint64_t q = k / 64, b = k % 64;
                limb cy = 0;
                for (size_t t = 0; t + q < sn; ++t) {
                    const limb lo = S0[t + q] >> b, hi = (b && t + q + 1 < sn) ? S0[t + q + 1] << (64 - b) : 0;
                    const unsigned __int128 s = (unsigned __int128)S[t] + (lo | hi) + cy;
                    S[t] = limb(s);
                    cy = limb(s >> 64);
                }
                for (size_t t = sn - q; cy && t < sn; ++t) cy = ++S[t] == 0;
                ++shifts;
            }
            // the bound (docs/proofs/bernoulli.md 4): zeta's absolute error in units of 2^-F (the powers', the
            // shifts' floors, one for the sum's own) over zeta >= 1, the tail, A's relative error; times |N_n|
            double emax = -1e300;
            for (uint64_t j = 3; j <= J; j += 2) emax = sbn4::algo::max(emax, lerr[size_t((j - 3) / 2)]);
            double sum = 0;
            for (uint64_t j = 3; j <= J; j += 2) sum += std::exp2(lerr[size_t((j - 3) / 2)] - emax);
            const double l_z = emax + std::log2(sum + std::exp2(-emax) * double(shifts + 2)) - double(F) + 0.01;
            const double l_tail = tail_log2(n, J) + 0.01;
            const double l_a = std::log2(aerr) - 64.0 * double(L);
            const double lm = sbn4::algo::max(l_z, sbn4::algo::max(l_tail, l_a));   // (relative to the largest: 2^-75000 is 0 in double)
            const double l_rel = lm + std::log2(std::exp2(l_z - lm) + std::exp2(l_tail - lm) + std::exp2(l_a - lm)) + 0.01;
            if (l_rel + num_bits(n) > -2) {
                c.rewind(m0);
                return false;
            }
        }
        // X = A S D_n (shapes La x (L + 3), then x dcap), N_n = round(X 2^(A.e - F))
        if constexpr (!M) {
            const size_t dn = den_limbs(n, Dl);
            std::memset(Dl + dn, 0, (dcap - dn) * 8);
        }
        limb *X1 = c.take(La + L + 3), *X = c.take(La + L + 3 + dcap);
        c.mul(X1, S, L + 3, Am, La);
        c.mul(X, X1, La + L + 3, Dl, dcap);
        if constexpr (!M) {
            const size_t xn = norm(X, La + L + 3 + dcap);
            const int64_t sh = F - A.e;
            SBN4_REQUIRE(sh > 0, "bernoulli: the fraction below the integer");
            const uint64_t q = uint64_t(sh) / 64, b = uint64_t(sh) % 64;
            const limb half = b ? (X[q] >> (b - 1)) & 1 : (X[q - 1] >> 63) & 1;
            bernoulli_entry &en = o.entry[(n - o.P->lo) / 2];
            limb *dst = o.limbs + en.num_off;
            const size_t cap = num_cap(n);
            size_t k = 0;
            for (; q + k < xn && k < cap; ++k) dst[k] = (X[q + k] >> b) | ((b && q + k + 1 < xn) ? X[q + k + 1] << (64 - b) : 0);
            SBN4_REQUIRE(q + k >= xn || ((X[q + k] >> b) == 0 && q + k + 1 >= xn), "bernoulli: N_n within its capacity");
            for (size_t t = k; t < cap; ++t) dst[t] = 0;
            if (half) core::add_1(dst, cap, 1);
            en.num_len = uint32_t(norm(dst, cap));
            const size_t dn = norm(Dl, dcap);
            std::memcpy(dst + en.num_len, Dl, dn * 8);
            en.den_len = uint32_t(dn);
        }
        c.rewind(mk);
        }
        if (n <= bottom) break;
        {   // A = A (2 pi)^2 / (n (n - 1))
            const auto mk2 = c.save();
            limb *t = c.take(2 * La), *q = c.take(2 * La + 1);
            c.mul(t, Am, La, Tm, La);
            if constexpr (!M) {
                const limb d = limb(n) * limb(n - 1);
                limb r = 0;
                core::div_short(q, &r, t, 2 * La, 1, &d, 1);
                fit(A, q, 2 * La + 1, A.e + T.e - 64, La);
                aerr += 3;
            }
            c.rewind(mk2);
        }
    bookkeeping:
        first = false;
        if (++since >= reduce_every) {   // the limbs follow N_n's bits (the meter: every step's shapes at each L)
            since = 0;
            const size_t Ln = limbs_b(n - 2, dmax);
            if (Ln < L && M) {
                L = Ln, F = 64 * int64_t(L), La = L + 1;
                continue;
            }
            if (Ln < L && !M) {
                const size_t d = L - Ln;
                for (uint64_t j = 3; j <= J; j += 2) {
                    const size_t i = size_t((j - 3) / 2);
                    limb *P = pw + off[i];
                    if (len[i] > d) {
                        std::memmove(P, P + d, (len[i] - d) * 8);
                        len[i] -= d;
                    } else {
                        len[i] = 0;
                    }
                    lerr[i] = std::log2(std::exp2(lerr[i] - 64.0 * double(d)) + 1);
                }
                // the largest powers drop out where the tail bound with the smaller J holds (their values go into it)
                while (J > 3 && tail_log2(n - 2, J - 2) < -(need_b(n - 2, dmax) + guard_bits)) J -= 2;
                L = Ln;
                F = 64 * int64_t(L);
                fit(A, Am, La, A.e, L + 1);
                fit(T, Tm, La, T.e, L + 1);
                La = L + 1;
                aerr = aerr * std::exp2(-64.0 * double(d)) + 1;
            }
        }
    }
    c.rewind(m0);
    return true;
}

// the table's layout: entries, then each n's num and den capacities
uint64_t table_layout(uint64_t lo, uint64_t hi, bernoulli_entry *entry) noexcept {
    uint64_t at = 0;
    for (uint64_t n = lo; n <= hi; n += 2) {
        const size_t i = size_t((n - lo) / 2);
        if (entry) entry[i] = bernoulli_entry{at, 0, 0};
        at += num_cap(n) + (n <= small_top ? 1 : den_cap(n));
    }
    return at;
}

struct job {
    const bernoulli_plan *P;
    block_out o;
    uint64_t tops[4 * 64 + 1];
    uint8_t *rank_mem;
    uint64_t stride;
    std::atomic<unsigned> next{0};
    std::atomic<unsigned> bad{0};
};
void rank_fn(void *p, unsigned rank, unsigned) {
    job &J = *static_cast<job *>(p);
    frame fr(J.rank_mem + uint64_t(rank) * J.stride, J.P->rank_frame);
    const exec ex{fr, team_view{}};
    ctx<false> c{ex};
    for (;;) {
        const unsigned b = J.next.fetch_add(1, std::memory_order_relaxed);
        if (b >= J.P->blocks) break;
        if (!run_block(c, J.o, J.tops[b], J.tops[b + 1] + 2)) J.bad.fetch_add(1, std::memory_order_relaxed);
    }
}

}  // namespace

status bernoulli_query(uint64_t lo, uint64_t hi, const bernoulli_limits &lim, bernoulli_plan &p) noexcept {
    std::memset(&p, 0, sizeof p);
    lo = (lo + 1) & ~uint64_t(1);
    hi &= ~uint64_t(1);
    if (hi > bernoulli_max_n || lo > hi) return status{code::unsupported, subject::size_limit, bernoulli_limit_n, 0};
    p.lo = lo, p.hi = hi;
    p.guard = guard_bits;
    const unsigned threads = sbn4::algo::max(1u, lim.threads);
    const uint64_t glo = sbn4::algo::max<uint64_t>(lo, small_top + 2);
    p.limbs = table_layout(lo, hi, nullptr);
    p.table_bytes = ((hi - lo) / 2 + 1) * sizeof(bernoulli_entry) + p.limbs * 8;
    if (glo > hi) {   // the small table alone
        p.threads = 1, p.blocks = 0;
        return status{};
    }
    p.blocks = blocks_for(glo, hi, threads);
    p.threads = sbn4::algo::min<unsigned>(threads, p.blocks);
    uint64_t tops[4 * 64 + 1];
    block_tops(glo, hi, p.blocks, tops);
    // pi: the largest block's precision (2 pi on L + 2 limbs)
    p.pi_limbs = 0;
    for (unsigned b = 0; b < p.blocks; ++b)
        p.pi_limbs = sbn4::algo::max<uint64_t>(p.pi_limbs, limbs_b(tops[b], block_dmax(tops[b], tops[b + 1] + 2)) + 2);
    // a rank's frame: the largest block's (its first step)
    uint64_t rf = 0;
    for (unsigned b = 0; b < p.blocks; ++b) {
        ctx<true> c;
        block_out o{&p, nullptr, nullptr, nullptr, size_t(p.pi_limbs), 0};
        run_block(c, o, tops[b], tops[b + 1] + 2);
        if (c.failed) return status{code::unsupported, subject::size_limit, 101, 0};
        rf = sbn4::algo::max(rf, c.peak);
    }
    p.rank_frame = (rf + 63) & ~uint64_t(63);
    series::series_limits sl;
    sl.threads = p.threads;
    series::constant_plan cp;
    const status s = series::constant_query(series::constant_id::pi, -64 * int64_t(p.pi_limbs + 1), sl, series::series_switches{}, cp);
    if (!s.ok()) return s;
    // (execute's takes: pi, then pi's frame; the job and the ranks' frames)
    const uint64_t pi_take = uint64_t(cp.limbs + int64_t(take_slack)) * 8 + 63;
    const uint64_t ranks = (sizeof(job) + 63) + (uint64_t(p.threads) * p.rank_frame + 64 + 63);
    p.frame_bytes = pi_take + sbn4::algo::max<uint64_t>(cp.frame_bytes, ranks);
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes)
        return status{code::insufficient, subject::memory_bytes, 0, p.frame_bytes};
    return status{};
}

status bernoulli_execute(const bernoulli_plan &p, const exec &e, void *storage, bernoulli_table &out) noexcept {
    bernoulli_entry *entry = static_cast<bernoulli_entry *>(storage);
    const uint64_t count = (p.hi - p.lo) / 2 + 1;
    limb *limbs = reinterpret_cast<limb *>(entry + count);
    table_layout(p.lo, p.hi, entry);
    out = bernoulli_table{p.lo, p.hi, entry, limbs};
    // the small ones
    for (uint64_t n = p.lo; n <= p.hi && n <= small_top; n += 2) {
        bernoulli_entry &en = entry[(n - p.lo) / 2];
        limbs[en.num_off] = small_num[n / 2];
        limbs[en.num_off + 1] = small_den[n / 2];
        en.num_len = 1, en.den_len = 1;
    }
    if (!p.blocks) return status{};
    frame_scope scope(e.stack);
    // pi
    series::series_limits sl;
    sl.threads = p.threads;
    series::constant_plan cp;
    const status s = series::constant_query(series::constant_id::pi, -64 * int64_t(p.pi_limbs + 1), sl, series::series_switches{}, cp);
    SBN4_REQUIRE(s.ok(), "bernoulli: pi as planned");
    (void)s;
    limb *pz = e.stack.take<limb>(size_t(cp.limbs) + take_slack);
    const fp::fxr rp = series::constant_execute(cp, exec{e.stack, e.team}, pz);
    const size_t pn = size_t(fp::len(rp.ns));
    job *J = new (e.stack.take<job>(1)) job{};
    J->P = &p;
    J->o = block_out{&p, entry, limbs, pz, pn, 64 * (rp.e - int64_t(pn))};
    block_tops(sbn4::algo::max<uint64_t>(p.lo, small_top + 2), p.hi, p.blocks, J->tops);
    J->stride = p.rank_frame;
    J->rank_mem = e.stack.take<uint8_t>(size_t(uint64_t(p.threads) * p.rank_frame + 64));
    J->rank_mem = reinterpret_cast<uint8_t *>((uintptr_t(J->rank_mem) + 63) & ~uintptr_t(63));
    if (p.threads > 1) team_run(team_view{e.team.t, e.team.base, p.threads}, rank_fn, J);
    else rank_fn(J, 0, 1);
    const bool bad = J->bad.load() != 0;
    J->~job();
    return bad ? status{code::integrity, subject::none, 0, 0} : status{};
}

}  // namespace sbn4::special
