// SPDX-License-Identifier: LGPL-3.0-or-later
// p(n) by the Hardy-Ramanujan-Rademacher series (partitions/pn.hpp; docs/design/partitions.md, docs/proofs/partitions.md).
// One translation unit in parts, included in this order at their places: partitions/pn_shared.inc (phase A),
// pn_big.inc (phase B, the mid terms' bound), pn_small.inc (phase C); here the plan's numbers, the integers, the run
// and its meter, the query and the execution.
#include "common/algo.hpp"
#include "partitions/pn.hpp"
#include "partitions/cospi.hpp"
#include "partitions/fixed.hpp"
#include "partitions/pn_double.hpp"
#include "api/fp.hpp"
#include "common/check.hpp"
#include "gen/entries.hpp"
#include "core/word.hpp"
#include "nt/hrr.hpp"
#include "nt/poly_sieve.hpp"
#include "plan/fexp.hpp"
#include "plan/fp.hpp"
#include "plan/fpow.hpp"
#include "plan/ftrig.hpp"
#include "series/constant.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <ctime>
#if defined(PN_SWITCHES)
#include <cstdlib>
#endif

namespace sbn4::partitions {

namespace {

using namespace detail;
constexpr double ln2 = 0.69314718055994530942;
constexpr size_t cdiv64(int64_t b) noexcept { return b <= 0 ? 0 : size_t((b + 63) / 64); }

// ---------------------------------------------------------------------------------------------------------------
// The plan's numbers (docs/proofs/partitions.md 1, 3)

// Rademacher's bound (Johansson 2012 eq. 1.8; constants rounded up): A / sqrt N + B sqrt(N / (n - 1)) sinh(c sqrt n / N),
// A = 44 pi^2 / (225 sqrt 3), B = pi sqrt 2 / 75, c = pi sqrt(2 / 3)
double rademacher(double n, double N) noexcept {
    const double A = 1.1143183348516376904 + 1e-12, B = 0.0592384391754448833 + 1e-12, c = 2.5650996603237281911 + 1e-12;
    const double z = c * std::sqrt(n) / N;
    const double lsinh = z > 20 ? z - ln2 : std::log(std::sinh(z));
    const double second = std::exp(std::log(B) + 0.5 * (std::log(N) - std::log(n - 1)) + lsinh);
    return A / std::sqrt(N) + second;
}
// the smallest N with the bound at most 0.24 (the bound decreases in N)
uint64_t terms_for(double n) noexcept {
    uint64_t lo = 1, hi = uint64_t(1) << 62;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (rademacher(n, double(mid)) <= 0.24) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

struct numbers {
    double nd, Cd, log2g[2][2];   // n, C, log2 G[r3][r2] (G = 4 sqrt(3^r3 / 2^r2) / (24 n - 1)), rounded up
};
numbers numbers_of(u128 n) noexcept {
    numbers v;
    v.nd = double(n);
    const double m = 24.0 * v.nd - 1.0;
    v.Cd = 3.14159265358979323846 * std::sqrt(m) / 6.0;
    for (int r3 = 0; r3 < 2; ++r3)
        for (int r2 = 0; r2 < 2; ++r2) v.log2g[r3][r2] = 2.0 + 0.5 * (r3 ? std::log2(3.0) : 0.0) - 0.5 * r2 - std::log2(m) + 1e-6;
    return v;
}
// log2 of a term's bound M e^X (M = 2^twos G, X = C / k), rounded up with 2 bits to spare
double log2_bound(const numbers &v, uint64_t k, unsigned twos, unsigned r3, unsigned r2) noexcept {
    return double(twos) + v.log2g[r3][r2] + v.Cd / double(k) / ln2 + 2.0;
}
// the work limbs of term k (any twos, r3, r2): a bound on its values' limbs at the term's grid
int64_t work_limbs(const numbers &v, uint64_t k, int64_t e) noexcept {
    const double L = log2_bound(v, k, 16, 1, 0);
    return int64_t((L + double(e) + 80.0 + v.Cd / double(k) / ln2) / 64.0) + 2;
}

// the phase B term's shapes (proofs 4b): all from k, its A_k(n)'s twos, r3, r2, count and the plan
struct bigshape {
    int64_t L, rho, lE, ehi;
    size_t fx, nef, fw, fc, fq;
};
bigshape big_shape(const numbers &v, int64_t T, uint64_t k, unsigned twos, unsigned r3, unsigned r2, unsigned count) noexcept {
    bigshape h;
    h.L = int64_t(std::ceil(log2_bound(v, k, twos, r3, r2)));
    h.rho = h.L - T + 8;
    h.lE = T - int64_t(std::ceil(double(twos) + v.log2g[r3][r2])) - 6;
    h.ehi = int64_t(std::floor(v.Cd / double(k) * (1 + 1e-9) / (64 * ln2))) + 1;
    const int64_t lk = 64 - __builtin_clzll(k);
    int64_t lm = 0;
    while ((int64_t(1) << lm) < int64_t(count) + 1) ++lm;
    h.fx = cdiv64(h.rho + 8) + 1;
    h.nef = cdiv64(h.rho) + 3;
    h.fw = cdiv64(h.rho + 4 + lk) + 1;
    h.fc = cdiv64(h.rho + 4 + lm) + 1;
    h.fq = cdiv64(h.rho + 80) + 1;
    return h;
}

constexpr int64_t floor_div64(int64_t a) noexcept { return a >> 6; }

// x truncated to its limbs at grid >= floor((leps - 1) / 64): error < 2^(leps - 1)
fx trunc(const fx &x, int64_t leps) noexcept {
    const int64_t n = fp::len(x.ns), g = floor_div64(leps - 1), keep = x.e - g;
    if (keep >= n) return x;
    SBN4_REQUIRE(keep >= 1, "pn: a shared value truncated to nothing");
    return fx{x.d + (n - keep), x.e, (x.ns & fp::sign_bit) | uint64_t(keep)};
}

// ---------------------------------------------------------------------------------------------------------------
// Integers: round(D 2^s) into a buffer, accumulators

// r = round(D 2^sh) for D = d[0 .. n) (half up); returns its limbs (room: n + max(sh, 0) / 64 + 2)
uint64_t round_shift(limb *r, const limb *d, int64_t n, int64_t sh) noexcept {
    while (n && !d[n - 1]) --n;
    if (!n) return 0;
    if (sh >= 0) {
        const int64_t q = sh >> 6, b = sh & 63;
        for (int64_t i = 0; i < q; ++i) r[i] = 0;
        limb carry = 0;
        for (int64_t i = 0; i < n; ++i) {
            r[q + i] = (d[i] << b) | carry;
            carry = b ? d[i] >> (64 - b) : 0;
        }
        r[q + n] = carry;
        return uint64_t(q + n + 1);
    }
    const int64_t drop = -sh, q = drop >> 6, b = drop & 63;
    if (q >= n) {   // D 2^sh < 1: rounds to 1 when its top bit is the half
        r[0] = q == n && b == 0 && (d[n - 1] >> 63) ? 1 : 0;
        return 1;
    }
    const int64_t hb = drop - 1;
    const bool up = (d[hb >> 6] >> (hb & 63)) & 1;
    const int64_t m = n - q;
    for (int64_t i = 0; i < m; ++i) {
        const limb lo = d[q + i] >> b, hi = (b && q + i + 1 < n) ? d[q + i + 1] << (64 - b) : 0;
        r[i] = lo | hi;
    }
    r[m] = 0;
    if (up)
        for (int64_t i = 0; i <= m; ++i)
            if (++r[i]) break;
    return uint64_t(m + 1);
}
// round(|t| 2^s) of an fp value
uint64_t round_scaled(limb *r, const fx &t, int64_t s) noexcept {
    const int64_t n = fp::len(t.ns);
    return n ? round_shift(r, t.d, n, 64 * (t.e - n) + s) : 0;
}

void acc_add(limb *acc, uint64_t acc_limbs, const limb *a, uint64_t n) noexcept {
    while (n && !a[n - 1]) --n;
    if (!n) return;
    SBN4_REQUIRE(n < acc_limbs, "pn: a term within its accumulator");
    limb c = core::add_n(acc, acc, a, n);
    for (uint64_t i = n; c && i < acc_limbs; ++i) c = ++acc[i] == 0;
    SBN4_REQUIRE(!c, "pn: an accumulator without overflow");
}

uint64_t now_ns() noexcept {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}

// k's factorization by trial division
nt::hrr_factors factor_small(uint64_t k) noexcept {
    nt::hrr_factors f;
    for (uint64_t p = 2; p * p <= k; p += p == 2 ? 1 : 2)
        if (k % p == 0) {
            unsigned c = 0;
            while (k % p == 0) k /= p, ++c;
            f.p[f.count] = p, f.e[f.count++] = uint8_t(c);
        }
    if (k > 1) f.p[f.count] = k, f.e[f.count++] = 1;
    return f;
}

// the small n: Euler's pentagonal recurrence in 128-bit integers (p(1000) < 2^105)
u128 small_p(uint64_t n, u128 *tab) noexcept {
    tab[0] = 1;
    for (uint64_t m = 1; m <= n; ++m) {
        __int128 s = 0;
        for (uint64_t j = 1;; ++j) {
            const uint64_t g1 = j * (3 * j - 1) / 2, g2 = j * (3 * j + 1) / 2;
            if (g1 > m) break;
            const __int128 t = __int128(tab[m - g1]) + (g2 <= m ? __int128(tab[m - g2]) : 0);
            s += (j & 1) ? t : -t;
        }
        tab[m] = u128(s);
    }
    return tab[n];
}

void must(const status &s) noexcept {
    SBN4_REQUIRE(s.ok(), "pn: an fp call within the planned frame");
    (void)s;
}

#include "partitions/pn_shared.inc"   // phase A: the shared values

#include "partitions/pn_big.inc"   // phase B: a large term; the mid terms' bound

#include "partitions/pn_small.inc"   // phase C: a small term

// ---------------------------------------------------------------------------------------------------------------
// The run (ctx<false>) and its meter (ctx<true>): the same takes in the same order

template <bool M> bool run(const pn_plan &p, ctx<M> &c, limb *out, pn_report *rep) noexcept {
    const u128 n = (u128(p.n_hi) << 64) | p.n_lo;
    const unsigned width = c.threads;
    const auto m0 = c.save();
    shared S;
    S.v = numbers_of(n);
    S.n = n;
    {
        const u128 m = n * 24 - 1;
        S.m24[0] = uint64_t(m), S.m24[1] = uint64_t(m >> 64);
    }
    S.e = p.e, S.T = p.T;
    S.fc = p.fc, S.fci = p.fci, S.fpk = p.fpk, S.fr = p.fr, S.fqs = p.fqs;
    const uint64_t t0 = M ? 0 : now_ns();
    if (!phase_a<M>(c, S, p, width)) return false;
    limb *pos = c.take(p.acc_limbs), *neg = c.take(p.acc_limbs);
    if constexpr (!M) {
        std::memset(pos, 0, p.acc_limbs * 8);
        std::memset(neg, 0, p.acc_limbs * 8);
    }
    const uint64_t t1 = M ? 0 : now_ns();
    uint64_t nonzero = 0;
    // phase B's large terms
    for (uint64_t k = 1; k <= p.kbt; ++k) {
        const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), n);
        if (!hv.sign) continue;
        ++nonzero;
        if (!big_term<M>(c, S, p, k, hv, pos, neg, p.acc_limbs)) return false;
    }
    const uint64_t t2 = M ? 0 : now_ns();
    // phase B's mid terms and phase C on the ranks
    if (p.kbt < p.N) {
        const auto mc = c.save();
        nt::poly_sieve_plan sp;
        if (p.sieve) {
            const nt::poly_form form = nt::linear_form(1, 0);
            nt::poly_sieve_spec spec{&form, 1, p.kb + 1, p.N + 1, 0};
            nt::poly_sieve_limits sl;
            sl.threads = width;
            if (!nt::poly_sieve_query(spec, sl, sp).ok()) return false;
        }
        limb *table = p.sieve ? c.take(size_t((sp.table_bytes + 7) / 8)) : nullptr;
        nt::poly_roots roots{};
        if (p.sieve) {   // (its frame before the ranks' memory, as the meter counts it)
            if constexpr (M) c.sub(sp.prepare_bytes);
            else roots = nt::poly_sieve_prepare(sp, c.e, table);
        }
        const uint64_t nroot = root_entries(p.N);
        uint32_t *root = reinterpret_cast<uint32_t *>(c.take(size_t((nroot * 4 + 7) / 8)));
        if constexpr (!M) {
            roots_job J{root, nroot, n};
            if (width > 1) team_run(c.e.team, roots_rank, &J);
            else roots_rank(&J, 0, 1);
        }
        const uint64_t stride = rank_stride_of(p);
        limb *rank_mem = c.take(size_t(stride * width / 8) + 8);
        if constexpr (!M) {
            phase_c C;
            C.S = &S;
            C.P = &p;
            C.sp = nullptr;
            C.mid.S = mid_slot(p);
            if (p.sieve) {
                C.roots = roots;
                C.sp = &sp;
            }
            uint8_t *rm = reinterpret_cast<uint8_t *>((uintptr_t(rank_mem) + 63) & ~uintptr_t(63));
            C.rank_mem = rm;
            C.rank_stride = stride;
            for (unsigned r = 0; r < width; ++r) std::memset(rm + r * stride + p.rank_frame, 0, 2 * 8 * p.rank_acc_limbs);
            C.next.store(p.kbt + 1);
            C.nonzero.store(0);
            C.rt = nt::hrr_roots{root, sbn4::algo::min(p.N, pn_root_max)};
            C.dc = dconst_of(S);
            C.dmax = double(p.T + PN_DOUBLE_BITS);
            if (width > 1) team_run(c.e.team, phase_c_rank, &C);
            else phase_c_rank(&C, 0, 1);
            nonzero += C.nonzero.load();
            for (unsigned r = 0; r < width; ++r) {
                const limb *rp = reinterpret_cast<const limb *>(rm + r * stride + p.rank_frame);
                acc_add(pos, p.acc_limbs, rp, p.rank_acc_limbs);
                acc_add(neg, p.acc_limbs, rp + p.rank_acc_limbs, p.rank_acc_limbs);
            }
        }
        c.rewind(mc);
    }
    if constexpr (!M) {
        rep->ns_shared = t1 - t0;
        rep->ns_big = t2 - t1;
        rep->ns_rest = now_ns() - t2;
        rep->terms_nonzero = nonzero;
        // the sum: pos - neg = S 2^e; p(n) = round(S); the check |S - p(n)| <= radius
        const limb borrow = core::sub_n(pos, pos, neg, size_t(p.acc_limbs));
        SBN4_REQUIRE(!borrow, "pn: a positive sum");
        (void)borrow;
        const int64_t q = p.e >> 6, b = p.e & 63;
        const limb frac_top = b ? (pos[q] << (64 - b)) | (q ? pos[q - 1] >> b : 0) : (q ? pos[q - 1] : 0);
        const bool up = frac_top >> 63;
        const double frac = std::ldexp(double(frac_top >> 11), -53);
        rep->distance = up ? 1.0 - frac : frac;
        rep->radius = p.radius;
        const uint64_t rl = p.acc_limbs - uint64_t(q);
        std::memset(out, 0, p.limbs * 8);
        for (uint64_t i = 0; i < rl && i < p.limbs; ++i) {
            const limb lo = pos[q + i] >> b, hi = (b && q + i + 1 < p.acc_limbs) ? pos[q + i + 1] << (64 - b) : 0;
            out[i] = lo | hi;
        }
        if (up)
            for (uint64_t i = 0; i < p.limbs; ++i)
                if (++out[i]) break;
        uint64_t ol = p.limbs;
        while (ol && !out[ol - 1]) --ol;
        rep->limbs = ol;
    }
    c.rewind(m0);
    (void)nonzero;
    return true;
}

// the plan at one width (without the frame): the shapes and the bounds
void shape_plan(u128 n, unsigned width, pn_plan &p, int64_t team_limbs = pn_team_limbs) noexcept {
    std::memset(&p, 0, sizeof p);
    p.n_lo = uint64_t(n), p.n_hi = uint64_t(n >> 64);
    p.threads = width;
    const numbers v = numbers_of(n);
    p.N = terms_for(v.nd);
    p.r_bound = rademacher(v.nd, double(p.N)) * (1 + 1e-9);
    int64_t lgN = 0;
    while ((uint64_t(1) << lgN) < p.N) ++lgN;
    p.e = lgN + 5;
    p.T = -p.e - 6;
    p.radius = double(p.r_bound) + double(p.N) * (std::ldexp(1.0, int(-p.e - 3)) + std::ldexp(1.0, int(-p.e - 1)));
    // phase B: the terms above pn_small_limbs work limbs, its large ones above pn_team_limbs (work_limbs decreases in k)
    auto last_above = [&](int64_t limbs) {
        uint64_t lo = 0, hi = p.N;   // the largest k <= N with work_limbs(k) > limbs, or 0
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo + 1) / 2;
            if (work_limbs(v, mid, p.e) > limbs) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    p.kb = last_above(pn_small_limbs);
    p.kbt = sbn4::algo::min(last_above(team_limbs), p.kb);
    p.root_max = sbn4::algo::min<uint64_t>(p.kb, pn_root_max);
    p.wc = p.kb < p.N ? work_limbs(v, p.kb + 1, p.e) : 0;
    // the shared values (proofs 3): from the first term's shapes (the largest), pi's kept part from the third's
    const bigshape b1 = big_shape(v, p.T, 1, 0, 1, 0, 0), b3 = big_shape(v, p.T, 3, 16, 1, 0, 15);
    p.fc = b1.fx + 2;
    p.fci = b1.fw + 1;
    p.fpk = sbn4::algo::min<uint64_t>(sbn4::algo::max<uint64_t>(b3.fc + 2, 5), p.fc + 1);
    p.fqs = size_t(p.wc + 6);
    p.fr = sbn4::algo::max<uint64_t>(b1.fq + 1, p.fqs);   // sqrt 3, sqrt 2 serve phase C's prefactors too (fqs limbs)
    p.leps_e1 = b1.lE - 3;
    // the result: p(n) < 2^(L1 + e)
    p.limbs = uint64_t((b1.L + 2) / 64 + 2);
    p.acc_limbs = uint64_t((b1.L + p.e + 16 + 64) / 64 + 2);
    // a rank's accumulators: its largest term's (a mid term's, else a small one's) and their sum
    const int64_t wr = p.kbt < p.kb ? work_limbs(v, p.kbt + 1, p.e) : p.wc;
    p.rank_acc_limbs = (uint64_t((double(wr) * 64 + double(p.e) + 128) / 64) + 3 + 7) & ~uint64_t(7);
    p.rank_frame = p.kb < p.N ? (rank_frame_of(p.wc) + 63) & ~uint64_t(63) : 0;   // (pn_query: the mid terms' too)
    p.sieve = p.N - p.kb > pn_sieve_min;
    if (p.sieve) {
        nt::poly_sieve_plan sp;
        const nt::poly_form form = nt::linear_form(1, 0);
        nt::poly_sieve_spec spec{&form, 1, p.kb + 1, p.N + 1, 0};
        nt::poly_sieve_limits sl;
        sl.threads = width;
        if (nt::poly_sieve_query(spec, sl, sp).ok()) {
            p.sieve_bytes = sp.table_bytes + sp.prepare_bytes;
            p.cursor_bytes = sp.cursor_bytes;
        }
    }
}

}  // namespace

namespace {
// the exp's range bounds the first term and exp(C) (fp_exp_kmax: 2^30 limbs, n to about 3.4e20)
bool exp_in_range(u128 n) noexcept {
    const numbers v = numbers_of(n);
    const uint64_t N = terms_for(v.nd);
    int64_t lgN = 0;
    while ((uint64_t(1) << lgN) < N) ++lgN;
    const bigshape b1 = big_shape(v, -(lgN + 5) - 6, 1, 0, 1, 0, 0);
    return exp_need_max(v.Cd, b1.lE - 3) <= plan::fp_exp_kmax(false);
}
}  // namespace

u128 pn_n_max() noexcept {
    u128 lo = pn_small_max, hi = u128(1) << 70;   // exp_in_range(lo), !exp_in_range(hi)
    while (hi - lo > 1) {
        const u128 mid = lo + (hi - lo) / 2;
        (exp_in_range(mid) ? lo : hi) = mid;
    }
    return lo;
}

status pn_query(u128 n, const pn_limits &lim, pn_plan &p) noexcept {
    const unsigned threads = lim.threads ? lim.threads : 1;
    if (n <= pn_small_max) {
        std::memset(&p, 0, sizeof p);
        p.n_lo = uint64_t(n), p.n_hi = uint64_t(n >> 64);
        p.threads = 1;
        p.small = 1;
        p.limbs = 2;
        p.frame_bytes = (pn_small_max + 1) * 16 + 63;
        if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes)
            return status{code::insufficient, subject::memory_bytes, 0, p.frame_bytes, lim.memory_bytes};
        return ok_status();
    }
    if (!exp_in_range(n)) return status{code::unsupported, subject::size_limit, spec::limit_fp_exp_limbs.id, 0, 0};
    // the budget ladder: the width halved down to one rank (each step's quote metered)
    uint64_t last = 0;
    for (unsigned w = threads;; w = w / 2) {
        pn_plan q;
        shape_plan(n, w, q, lim.team_limbs > 0 ? lim.team_limbs : pn_team_limbs);
        {   // a rank's frame holds a mid term's too (its bound: the meter of the bound shape)
            shared S;
            S.v = numbers_of(n);
            S.n = n;
            S.e = q.e, S.T = q.T;
            S.fc = q.fc, S.fci = q.fci, S.fpk = q.fpk, S.fr = q.fr, S.fqs = q.fqs;
            S.C = S.Ci = S.pi = S.R3 = S.R2 = nullptr;
            const uint64_t mf = mid_frame(q, S);
            if (mf >= UINT64_MAX / 8) return status{code::unsupported, subject::size_limit, spec::limit_ntt48_root_order.id, 0, 0};
            q.rank_frame = sbn4::algo::max<uint64_t>(q.rank_frame, (mf + 63) & ~uint64_t(63));
        }
        ctx<true> c{w};
        c.budget = lim.memory_bytes;
        if (!run<true>(q, c, nullptr, nullptr) || c.failed)
            return status{code::unsupported, subject::size_limit, spec::limit_ntt48_root_order.id, 0, 0};
        q.frame_bytes = c.peak;
        if (last && q.frame_bytes >= last) {   // no saving at this width: not a step
            if (w == 1) break;
            continue;
        }
        last = q.frame_bytes;
        if (!lim.memory_bytes || q.frame_bytes <= lim.memory_bytes) {
            p = q;
            return ok_status();
        }
        if (w == 1) break;
    }
    return status{code::insufficient, subject::memory_bytes, 0, last, lim.memory_bytes};
}

status pn_execute(const pn_plan &p, const exec &e, limb *out, pn_report &rep) noexcept {
    std::memset(&rep, 0, sizeof rep);
    const u128 n = (u128(p.n_hi) << 64) | p.n_lo;
    if (p.small) {
        frame_scope scope(e.stack);
        u128 *tab = e.stack.take<u128>(pn_small_max + 1);
        const u128 v = small_p(uint64_t(n), tab);
        out[0] = uint64_t(v), out[1] = uint64_t(v >> 64);
        rep.limbs = out[1] ? 2 : 1;
        return ok_status();
    }
    const unsigned width = p.threads;
    const exec ex{e.stack, width > 1 ? team_part(e.team, 0, width) : team_view{}};
    ctx<false> c{ex, width};
    const bool ok = run<false>(p, c, out, &rep);
    SBN4_REQUIRE(ok, "pn: the run as planned");
    (void)ok;
    if (!(double(rep.distance) <= double(p.radius))) return status{code::integrity, subject::none, 0, 0, 0};
    return ok_status();
}

}  // namespace sbn4::partitions
