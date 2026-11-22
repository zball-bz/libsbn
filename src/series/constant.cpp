// SPDX-License-Identifier: LGPL-3.0-or-later
// The constants (series/constant.hpp).
#include "series/constant.hpp"
#include "common/query_count.hpp"
#include "api/fp.hpp"
#include "common/check.hpp"
#include "core/word.hpp"
#include "series/catalog.hpp"
#include "series/gen/constant_tables.hpp"
#include "series/logn.hpp"
#include "common/algo.hpp"
#include <cmath>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace sbn4::series {
namespace {

using fp::fx;
using fp::fxr;
using fp::limb;

constexpr uint64_t take_bytes(int64_t limbs) noexcept { return limbs > 0 ? ((uint64_t(limbs) * 8 + 63) & ~uint64_t(63)) + 64 : 0; }
constexpr int64_t grid_of(int64_t leps) noexcept { return (leps - 2) >> 6; }   // the fp results' grid L2

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}
status unsupported(uint32_t limit) noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = limit;
    return s;
}

// a series value as an fp number on its own limbs: aligned to a limb exponent in place (its room holds one more limb)
fx as_fx(value &v) noexcept {
    if (!v.n) return fx{v.p, 0, 0};
    const int64_t s = ((v.e2 % 64) + 64) % 64, q = (v.e2 - s) / 64;
    if (s) {
        const limb top = v.p[v.n - 1] >> (64 - s);
        for (uint64_t i = v.n - 1; i > 0; --i) v.p[i] = v.p[i] << s | v.p[i - 1] >> (64 - s);
        v.p[0] <<= s;
        if (top) v.p[v.n++] = top;
        v.e2 -= s;
    }
    return fx{v.p, q + int64_t(v.n), uint64_t(v.n) | (v.neg ? fp::sign_bit : 0)};
}
// v *= c exactly (|c| < 2^63; v's room one more limb)
void times(value &v, int64_t c) noexcept {
    if (c < 0) v.neg ^= 1, c = -c;
    if (!v.n || c == 1) return;
    const limb carry = core::mul_1(v.p, v.p, v.n, limb(c));
    if (carry) v.p[v.n++] = carry;
}

// The fp operations' frames at the shapes execution can meet (their quotes; inline k: none)
uint64_t div_frame(int64_t k, int64_t nb, unsigned threads) noexcept {
    uint64_t f = 0;
    for (int64_t kk = sbn4::algo::max<int64_t>(k - 2, 1); kk <= k; ++kk)
        for (int64_t b : {nb, kk + 2, (kk + 2) / 2, int64_t(3)}) {
            if (kk <= plan::fp_inline_max || b < 1) continue;
            plan::fp_plan q{};
            if (plan::fp_div_query(kk, b, plan::mul_limits{0, threads}, q).ok()) f = sbn4::algo::max(f, q.frame_bytes);
        }
    return f;
}
uint64_t rsqrt_frame(int64_t k, unsigned threads) noexcept {
    plan::fp_plan q{};
    return k > plan::fp_inline_max && plan::fp_rsqrt_query(k, 1, plan::mul_limits{0, threads}, q).ok() ? q.frame_bytes : 0;
}
uint64_t mul_frame(const fp::mulshape &s, unsigned threads) noexcept {
    plan::fp_plan q{};
    return s.k > plan::fp_inline_max && plan::fp_mul_query(s, false, plan::mul_limits{0, threads}, q).ok() ? q.frame_bytes : 0;
}

// the exponent of two the binary recipe's sum carries: S = 2^scale N / D
int64_t binary_scale(const series_plan &c) noexcept {
    return c.F.kind == recipe::binary ? c.F.term.shift - int64_t(c.F.term.stride) * int64_t(c.end - 1) : 0;
}

constexpr double log2_value[constant_count] = {1.6517, 1.4427, -0.5288, 0.2655, -0.1266, 1.6517, -0.5288, 0.2655,
                                               -0.7927};   // upper


// ---- gamma = A / B - C / B^2 - ln n (docs/design/gamma.md 1, 6) ----
// The bound in units of 2^leps (P = -leps): Brent-McMillan 24 e^-8n <= 1/8 (n = 2^m); A and B each relative
// 2^-(P + 10), A / B < 2^5: 1/16; q = E / (D^3 + D T) to 2^(leps - 6) after D^2, Y = D^2 + T, Z = D Y relative 2^-(P + 16):
// < 1/64 + 1/512; C / B^2 (its series to 2^(leps - 6), five relative operations 2^-rel_c with rel_c 12 bits past it):
// < 3/128; ln n (its series 2^(leps - 8), its quotient 2^(leps - 6)): < 1/32; the two sums 2^(leps - 4) and 2^(leps - 1);
// the terms of A and B past the precision's need (Brent-Johansson's N cut to harmonic_terms(n, P + 5)): 1/32.
// Total < 0.88.
//
// Every operation of the A / B path runs at a fixed shape: the operands padded or cut to kx limbs (normalized) and each
// result's grid set so that it has kx limbs, the relative error then below 2^(130 - 64 kx) (gamma_grid); C's path the
// same at kc limbs.
constexpr double log2e = 1.4426950408889634074;
int64_t rel_limbs(int64_t rel) noexcept { return (rel + 130 + 63) / 64; }
// leps for a product of k limbs: L2 = ea + eb - k (mul_shape), for a quotient of k limbs: L2 = ea - eb + 1 - k (div_need)
int64_t mul_grid(const fx &a, const fx &b, int64_t k) noexcept { return 64 * (a.e + b.e - k) + 2; }
int64_t div_grid(const fx &a, const fx &b, int64_t k) noexcept { return 64 * (a.e - b.e + 1 - k) + 2; }
// a sum of two positive numbers to k limbs below its top: L1 = max(ea, eb) - k, relative 2^(65 - 64 k)
int64_t add_grid(const fx &a, const fx &b, int64_t k) noexcept { return 64 * (sbn4::algo::max(a.e, b.e) - k) + 1; }
// log2 B >= log2 t_n = 2n log2 n - 2 log2 n!
double gamma_lb(uint64_t n) noexcept {
    return 2 * double(n) * std::log2(double(n)) - 2 * log2_linear_sum(1, 0, 1, n + 1).hi - 1e-6 * double(n);
}
// the frames of a k-limb product whose operands may each have a zero top limb (k - 1 limbs)
uint64_t mul_frame_k(int64_t k, unsigned threads) noexcept {
    uint64_t f = 0;
    for (const fp::mulshape s : {fp::mulshape{k, k, k, false}, fp::mulshape{k, k - 1, k, true},
                                 fp::mulshape{k, k, k - 1, true}, fp::mulshape{k, k - 1, k - 1, true}})
        f = sbn4::algo::max(f, mul_frame(s, threads));
    return f;
}
// output rooms: a product up to its full shape, a quotient k, a sum k + 1
constexpr int64_t mul_room(int64_t k) noexcept { return 2 * k; }

// Brent-McMillan's n (gamma.md 8): the least c 2^j at or above the bound's for each odd c to 15, the one whose terms
// cost the least: N (harmonic_terms(n, P + 5)) times 1 + odd_cost + odd_bit_cost log2 c for c > 1 (U's odd part: two
// more products a merge, U_L T_R no longer a shift), or the switch's n. Measured W1 (bench/runs/2026-11-04_gamma_n):
// a term costs 1.07-1.29 times 2^m's with c > 1; at 10^6 digits (2^19 1.82 times the bound's) 9 2^15 0.949 and 5 2^16
// 0.944 of 2^19, at 3 10^5 and 3 10^6 digits 2^m the fastest; the model picks within 0.5 % of the fastest at all three.
// Below 2^17 bits only 2^m: the log formula's search (35-90 us) and the odd powers' plan outweigh the terms saved.
constexpr double odd_cost = 0.10, odd_bit_cost = 0.04, odd_min_bits = 131072;
uint64_t gamma_n_of(double P, uint64_t forced) noexcept {
    const double nmin = (P + 3 + std::log2(24.0)) / (8 * log2e);   // 24 e^-8n <= 2^(leps - 3)
    if (forced) return double(forced) >= nmin ? forced : 0;
    uint64_t best = 0;
    double best_cost = 0;
    for (uint64_t c = 1; c <= (P < odd_min_bits ? 1 : 15); c += 2) {
        uint64_t n = c;
        while (double(n) < nmin) n *= 2;
        const double cost = double(harmonic_terms(n, P + 5)) * (c > 1 ? 1 + odd_cost + odd_bit_cost * std::log2(double(c)) : 1);
        if (!best || cost < best_cost) best = n, best_cost = cost;
    }
    return best;
}

void reset_head(constant_plan &p) noexcept;

status gamma_query(int64_t leps, const series_limits &lim, const series_switches &sw, constant_plan &p) noexcept {
    SBN4_COUNT_QUERY(constant);   // (one count per constant planned: a table hit, gamma, a formula)
    reset_head(p);
    if (leps > -64 || leps < -(int64_t(1) << 40)) return unsupported(constant_limit_precision);
    p.id = constant_id::gamma, p.kind = terminal::gamma, p.leps = leps;
    p.log2_value = log2_value[unsigned(constant_id::gamma)];
    p.threads = sbn4::algo::max(lim.threads, 1u);
    const double P = double(-leps);
    const uint64_t n = gamma_n_of(P, sw.gamma_n);
    if (!n || n >= (uint64_t(1) << 31)) return unsupported(harmonic_limit_n);
    const unsigned m = unsigned(__builtin_ctzll(n));
    p.bm_n = n, p.bm_m = m;
    series_limits sl = lim;
    sl.memory_bytes = 0;   // the whole quote is checked below
    if (const status s = harmonic_query(n, harmonic_terms(n, P + 5), P + 10, sl, sw, p.h); !s.ok()) return s;
    // C = S_C / (4n), S_C in [1, 1.07]: S_C within 2^(leps - 6) 4n B^2
    const double lb = gamma_lb(n);
    const double bits_c = sbn4::algo::max(64.0, P + 6 - std::log2(4.0 * double(n)) - 2 * lb);
    series_facts F{};
    if (const status s = series_analyze(bm_refinement(n), F); !s.ok()) return s;
    if (const status s = series_query(F, bits_c, sl, sw, p.comp[0]); !s.ok()) return s;
    p.coeff[0] = 1;
    // ln n = sum_i c_i S_i / divisor (series/logn.hpp; n = 2^m: m log 2, Zuniga's 2 / 1, without the search): each
    // component's series within 2^(leps - 8 - L) and its division 2^(leps - 6 - L), L = ceil log2 of their count
    log_formula lf{};
    if (n >> m == 1) {
        lf.n = n, lf.count = 1, lf.d = 1, lf.term[0] = log_term{2, 1, int64_t(m), 0, 0};
    } else {
        log_formula other{};
        if (const status s = log_formula_query(n, lf, other); !s.ok()) return s;
    }
    const constant_formula f = log_constant(lf);
    if (f.n + 1 > constant_max_components) return unsupported(constant_limit_formula);
    p.n = 1 + f.n, p.divisor = f.divisor;
    unsigned L = 0;
    while ((1u << L) < f.n) ++L;
    const int64_t dl = leps - 6 - int64_t(L), gl = grid_of(dl);
    p.op_leps[1] = dl, p.op_leps[2] = dl - 256;   // the components' divisions, their sums (exact)
    int64_t etop = 1, kl = 0;
    for (unsigned i = 0; i < f.n; ++i) {
        if (const status s = series_analyze(f.term[i], F); !s.ok()) return s;
        const double lc = std::log2(double(std::abs(f.coeff[i]))) - std::log2(double(f.divisor));
        const double lq = lc + series_abs_tail_log2(F, F.term.begin);
        if (!(lq < 0x1p40)) return unsupported(constant_limit_magnitude);   // (before its series is planned)
        if (const status s = series_query(F, P + 8 + L + lc, sl, sw, p.comp[1 + i]); !s.ok()) return s;
        p.coeff[1 + i] = f.coeff[i];
        const int64_t et = int64_t(std::floor(lq / 64)) + 2;
        etop = sbn4::algo::max(etop, et), kl = sbn4::algo::max(kl, et - gl + 2);
    }
    // C / B^2 <= 1.07 / (4n B^2)
    const double lcb = std::log2(1.07 / (4.0 * double(n))) - 2 * lb;
    p.rel_c = int32_t(sbn4::algo::max(64.0, std::ceil(lcb + P + 12)));
    const int64_t kx = rel_limbs(-leps + 16), kc = rel_limbs(p.rel_c);
    const int64_t kq = 2 - ((leps - 8) >> 6);   // a quotient below 2^5 at 2^(leps - 6): e_top <= 2
    const int64_t ks = etop + 2 - gl;           // ln n's sums: their top and a carry above the components' grid
    p.room[0] = kx, p.room[1] = kc, p.room[2] = kq, p.room[3] = sbn4::algo::max(ks, kl);
    p.op_leps[0] = leps - 1;
    p.limbs = sbn4::algo::max(kq, p.room[3]) + 2;   // gamma = s1 - ln n at 2^(leps - 1)
    // the frame: ln n (two sums) and C kept; the series one at a time (their values and quotients); then A and B's
    // roots and the terminal's values
    uint64_t f1 = 0;
    for (unsigned i = 0; i < p.n; ++i) {
        const series_plan &c = p.comp[i];
        const int64_t kd = i ? kl : kc;
        const uint64_t rooms = take_bytes(int64_t(c.n_room) + 3) + take_bytes(int64_t(c.d_room) + 3) + take_bytes(kd);
        f1 = sbn4::algo::max(f1, rooms + sbn4::algo::max(c.frame_bytes, div_frame(kd, int64_t(c.d_room) + 2, p.threads)));
    }
    const uint64_t kept = 2 * take_bytes(p.room[3]) + take_bytes(kc);
    const uint64_t roots = take_bytes(int64_t(p.h.room[0]) + 1) + take_bytes(int64_t(p.h.room[1]) + 1) +
                           take_bytes(int64_t(p.h.room[2]) + 1) + (p.h.lcm ? take_bytes(int64_t(p.h.room[3]) + 1) : 0);
    // dx tx ex (mx) d2 y zz q ib x cb s1
    const uint64_t temps = (p.h.lcm ? 4 : 3) * take_bytes(kx) + 2 * take_bytes(mul_room(kx)) + take_bytes(kx + 1) +
                           take_bytes(kq) + take_bytes(kc) + 2 * take_bytes(mul_room(kc)) + take_bytes(kq + 1);
    const uint64_t ops = sbn4::algo::max({mul_frame_k(kx, p.threads), mul_frame_k(kc, p.threads),
                                   div_frame(kq, kx, p.threads), div_frame(kq, kx - 1, p.threads),
                                   div_frame(kc, kx, p.threads), div_frame(kc, kx + 1, p.threads)});
    p.frame_bytes = kept + sbn4::algo::max(f1, roots + sbn4::algo::max(p.h.frame_bytes, temps + ops)) + 256;
    p.worker_stack_bytes = p.h.worker_stack_bytes;
    for (unsigned i = 0; i < p.n; ++i) p.worker_stack_bytes = sbn4::algo::max(p.worker_stack_bytes, p.comp[i].worker_stack_bytes);
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    return ok_status();
}

// x as exactly k limbs: its top k (cut) or zero-padded below, in z (k limbs)
fx exactly(limb *z, const fx &x, int64_t k) noexcept {
    const int64_t nx = fp::len(x.ns);
    if (nx >= k) {
        std::memcpy(z, x.d + (nx - k), size_t(k) * 8);
    } else {
        std::memset(z, 0, size_t(k - nx) * 8);
        std::memcpy(z + (k - nx), x.d, size_t(nx) * 8);
    }
    return fx{z, x.e, uint64_t(k) | (x.ns & fp::sign_bit)};
}

fxr gamma_execute(const constant_plan &p, const exec &e, limb *z) noexcept {
    frame_scope scope(e.stack);
    auto take = [&](int64_t limbs) { return e.stack.take<limb>(size_t(limbs)); };
    const int64_t leps = p.leps, kx = p.room[0], kc = p.room[1], kq = p.room[2];
    // C = S_C / (4n) at kc limbs; ln n = sum_i c_i S_i / divisor (each quotient at op_leps[1], the sums exact)
    limb *acc[2] = {take(p.room[3]), take(p.room[3])}, *cz = take(kc);
    fx Lsum{acc[0], 0, 0};
    unsigned cur = 0;
    fxr cr{};
    for (unsigned i = 0; i < p.n; ++i) {
        const auto mk = e.stack.save();
        const series_plan &c = p.comp[i];
        value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
        series_execute(c, e, N, D);
        if (!i) {
            times(D, int64_t(4 * p.bm_n));
            const fx a = as_fx(N), b = as_fx(D);
            SBN4_INVARIANT(fp::div(e, cr, cz, a, b, div_grid(a, b, kc)).ok(), "gamma: C within its quote");
        } else {
            times(N, p.coeff[i]);
            times(D, int64_t(p.divisor));
            N.e2 += binary_scale(c);
            const fx a = as_fx(N), b = as_fx(D);
            limb *q = take(p.room[3]);
            fxr qr{};
            SBN4_INVARIANT(fp::div_need(a, b, p.op_leps[1]) <= p.room[3] && fp::div(e, qr, q, a, b, p.op_leps[1]).ok(),
                           "gamma: a component of ln n within its quote");
            if (i == 1) {
                std::memcpy(acc[cur], q, size_t(fp::len(qr.ns)) * 8);
                Lsum = fx{acc[cur], qr.e, qr.ns};
            } else {
                const fx qv{q, qr.e, qr.ns};
                SBN4_INVARIANT(fp::addsub_need(Lsum, qv, p.op_leps[2]) <= p.room[3], "gamma: ln n's sum within its room");
                const fxr s = core::fp::add(acc[cur ^ 1], Lsum, qv, p.op_leps[2]);
                cur ^= 1, Lsum = fx{acc[cur], s.e, s.ns};
            }
        }
        e.stack.rewind(mk);
    }
    // A and B: the root's D, T, E (and M with the lcm: A = E / (M D^2))
    value hd{take(int64_t(p.h.room[0]) + 1), 0, 0, 0, 0}, ht{take(int64_t(p.h.room[1]) + 1), 0, 0, 0, 0},
        he{take(int64_t(p.h.room[2]) + 1), 0, 0, 0, 0}, hm{};
    if (p.h.lcm) hm = value{take(int64_t(p.h.room[3]) + 1), 0, 0, 0, 0};
    harmonic_value hv{hd, ht, he, hm};
    harmonic_execute(p.h, e, hv);
    const fx D = exactly(take(kx), as_fx(hv.d), kx), T = exactly(take(kx), as_fx(hv.t), kx),
             E = exactly(take(kx), as_fx(hv.e), kx);
    const fx Mn = p.h.lcm ? exactly(take(kx), as_fx(hv.m), kx) : D;   // A's normalization
    limb *d2 = take(mul_room(kx)), *y = take(kx + 1), *zz = take(mul_room(kx)), *q = take(kq), *ib = take(kc),
         *x = take(mul_room(kc)), *cb = take(mul_room(kc)), *s1 = take(kq + 1);
    // D2 = D^2, Y = D2 + T, Z = Mn Y: q = E / Z = A / B; 1 / B = D2 / Y; C / B^2 = (C / B) / B
    fxr r{};
    SBN4_INVARIANT(fp::mul(e, r, d2, D, D, mul_grid(D, D, kx)).ok(), "gamma: D^2");
    const fx D2{d2, r.e, r.ns};
    r = core::fp::add(y, D2, T, add_grid(D2, T, kx));
    const fx Y{y, r.e, r.ns};
    SBN4_INVARIANT(fp::mul(e, r, zz, Mn, Y, mul_grid(Mn, Y, kx)).ok(), "gamma: D Y");
    const fx Z{zz, r.e, r.ns};
    SBN4_INVARIANT(fp::div_need(E, Z, leps - 6) <= kq && fp::div(e, r, q, E, Z, leps - 6).ok(), "gamma: A / B");
    const fx Q{q, r.e, r.ns};
    SBN4_INVARIANT(fp::div(e, r, ib, D2, Y, div_grid(D2, Y, kc)).ok(), "gamma: 1 / B");
    const fx IB{ib, r.e, r.ns}, Cv{cz, cr.e, cr.ns};
    SBN4_INVARIANT(fp::mul(e, r, x, Cv, IB, mul_grid(Cv, IB, kc)).ok(), "gamma: C / B");
    const fx X{x, r.e, r.ns};
    SBN4_INVARIANT(fp::mul(e, r, cb, X, IB, mul_grid(X, IB, kc)).ok(), "gamma: C / B^2");
    const fx CB{cb, r.e, r.ns | fp::sign_bit}, L{Lsum.d, Lsum.e, Lsum.ns ^ fp::sign_bit};
    SBN4_INVARIANT(fp::addsub_need(Q, CB, leps - 4) <= kq + 1, "gamma: q - C / B^2 within its room");
    r = core::fp::add(s1, Q, CB, leps - 4);
    return core::fp::add(z, fx{s1, r.e, r.ns}, L, p.op_leps[0]);
}
}  // namespace

const char *constant_name(constant_id id) noexcept {
    static constexpr const char *names[constant_count] = {"pi", "e", "log2", "zeta3", "catalan", "pi_machin", "log2_machin",
                                                          "zeta3_az", "gamma"};
    return unsigned(id) < constant_count ? names[unsigned(id)] : "?";
}

namespace {
// The catalog's formula into f: its header, every coefficient and the terms [0, n) (the rest of term[] untouched: the
// queries read the first n; bsplit.md 9.2 D, a 38 KB formula cleared for one or three series)
void formula_of(constant_id id, constant_formula &f) noexcept {
    f.kind = terminal::ratio, f.n = 1, f.divisor = 1, f.offset = 0, f.scale = 0, f.root = 0;
    for (int64_t &c : f.coeff) c = 0;
    f.coeff[0] = 1;
    f.log2_value = unsigned(id) < constant_count ? log2_value[unsigned(id)] : 0;
    switch (id) {
        case constant_id::pi:
            f.kind = terminal::root_ratio, f.term[0] = chudnovsky(), f.scale = 426880, f.root = 10005;
            break;
        case constant_id::e: f.term[0] = e_minus_one(), f.offset = 1; break;
        case constant_id::log2: f.term[0] = log2_zuniga(), f.divisor = 2; break;
        case constant_id::zeta3: f.term[0] = zeta3_zuniga(), f.divisor = 48; break;
        case constant_id::zeta3_az: f.term[0] = zeta3(), f.divisor = 64; break;
        case constant_id::catalan: f.term[0] = catalan_pilehrood(), f.divisor = 2; break;
        case constant_id::pi_machin:   // pi = 16 acot(5) - 4 acot(239), acot(m) = m S_m
            f.n = 2, f.term[0] = acot(5), f.coeff[0] = 80, f.term[1] = acot(239), f.coeff[1] = -956;
            break;
        case constant_id::gamma: f.n = 0; break;   // no formula of this kind: constant_query(id) plans it (gamma_query)
        case constant_id::log2_machin:   // log 2 = 18 acoth(26) - 2 acoth(4801) + 8 acoth(8749)
            f.n = 3, f.term[0] = acoth(26), f.coeff[0] = 468, f.term[1] = acoth(4801), f.coeff[1] = -9602;
            f.term[2] = acoth(8749), f.coeff[2] = 69992;
            break;
    }
}
}  // namespace

constant_formula constant_of(constant_id id) noexcept {
    constant_formula f{};
    formula_of(id, f);
    return f;
}

namespace {
// The plan's fields before its parts (comp, h) as value-initialization gives them, zeros; the parts are their own
// queries' (series_query, harmonic_query reset what they plan), the rest unspecified (constant.hpp)
void reset_head(constant_plan &p) noexcept {
    static_assert(std::is_standard_layout_v<constant_plan> && std::is_trivially_copyable_v<constant_plan>);
    std::memset(static_cast<void *>(&p), 0, offsetof(constant_plan, comp));
}
// The catalog's tables (bsplit.md 9.3): pi, e, log 2, zeta(3), Catalan, gamma (not the independent formulas the gates
// check against)
const gen::constant_table *table_of(constant_id id) noexcept {
    switch (id) {
        case constant_id::pi: return &gen::table_pi;
        case constant_id::e: return &gen::table_e;
        case constant_id::log2: return &gen::table_log2;
        case constant_id::zeta3: return &gen::table_zeta3;
        case constant_id::catalan: return &gen::table_catalan;
        case constant_id::gamma: return &gen::table_gamma;
        default: return nullptr;
    }
}
// A table plan where the table holds the precision: the value's top limbs on the grid g = floor((leps - 1) / 64), so
// that their truncation (below 2^(64 g) <= 2^(leps - 1)) and the table's (below 2^-8192 <= 2^(leps - 1)) leave it
// within 2^leps. op_leps[0] holds g, room[0] the limbs.
bool table_query(constant_id id, int64_t leps, const series_limits &lim, const series_switches &sw,
                 constant_plan &p) noexcept {
    const gen::constant_table *t = sw.tables ? table_of(id) : nullptr;
    constexpr int64_t frac_bits = 64 * int64_t(gen::constant_table_limbs);
    if (!t || leps > 0 || leps < 1 - frac_bits) return false;
    reset_head(p);
    p.id = id, p.kind = terminal::table, p.leps = leps, p.n = 0;
    p.log2_value = log2_value[unsigned(id)];
    p.threads = sbn4::algo::max(lim.threads, 1u);
    const int64_t g = (leps - 1) >> 6;   // (floor: leps <= 0)
    p.op_leps[0] = g;
    p.room[0] = -g + (t->units ? 1 : 0);
    p.limbs = p.room[0] + 1;
    p.frame_bytes = 128;
    return true;
}
}  // namespace

status constant_query(constant_id id, int64_t leps, const series_limits &lim, const series_switches &sw,
                      constant_plan &p) noexcept {
    if (unsigned(id) >= constant_count) return reset_head(p), unsupported(constant_limit_id);
    if (table_query(id, leps, lim, sw, p)) {
        SBN4_COUNT_QUERY(constant);
        if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
        return ok_status();
    }
    if (id == constant_id::gamma) return gamma_query(leps, lim, sw, p);
    constant_formula f;   // (its header and first n terms: formula_of)
    formula_of(id, f);
    const status s = constant_query(f, leps, lim, sw, p);
    p.id = id;
    return s;
}

status constant_query(const constant_formula &f, int64_t leps, const series_limits &lim, const series_switches &sw,
                      constant_plan &p) noexcept {
    SBN4_COUNT_QUERY(constant);
    reset_head(p);
    if (f.n < 1 || f.n > constant_max_components || !f.divisor || f.divisor >> 63) return unsupported(constant_limit_formula);
    if (leps > 0 || leps < -(int64_t(1) << 40)) return unsupported(constant_limit_precision);
    p.kind = f.kind, p.n = f.n, p.leps = leps, p.divisor = f.divisor, p.offset = f.offset;
    p.log2_value = f.log2_value;
    p.scale = f.scale, p.root = f.root, p.threads = sbn4::algo::max(lim.threads, 1u);
    sbn4::algo::copy(f.coeff, f.coeff + constant_max_components, p.coeff);
    series_limits sl = lim;
    sl.memory_bytes = 0;   // the whole quote is checked below
    uint64_t frame = 0, stack = 0;
    if (f.kind == terminal::ratio) {
        // each component: its series and its division 2^(leps - 1 - L) each (n 2^(leps - L) <= 2^leps, L = ceil log2 n)
        unsigned L = 0;
        while ((1u << L) < f.n) ++L;
        const int64_t dleps = leps - 1 - int64_t(L), g = grid_of(dleps);
        p.op_leps[0] = dleps;
        int64_t etop = 1;   // the sum's (the offset's limb included)
        uint64_t comp_frame = 0;
        for (unsigned i = 0; i < f.n; ++i) {
            series_facts F{};
            if (const status s = series_analyze(f.term[i], F); !s.ok()) return s;
            const double lc = std::log2(double(std::abs(f.coeff[i]))) - std::log2(double(f.divisor));
            const double bits = double(-leps) + 1 + L + lc;
            // |q_i| <= |c_i| / divisor sum |term_k|: its top limb (a sum of growing terms can be large: gamma.md 3;
            // refused before its series is planned)
            const double lq = lc + series_abs_tail_log2(F, F.term.begin);
            if (!(lq < 0x1p40)) return unsupported(constant_limit_magnitude);
            if (const status s = series_query(F, bits, sl, sw, p.comp[i]); !s.ok()) return s;
            const series_plan &c = p.comp[i];
            const int64_t et = int64_t(std::floor(lq / 64)) + 2, k = et - g;
            etop = sbn4::algo::max(etop, et);
            p.room[0] = sbn4::algo::max(p.room[0], k + 2);
            const uint64_t rooms = take_bytes(int64_t(c.n_room) + 3) + take_bytes(int64_t(c.d_room) + 3);
            const uint64_t div = take_bytes(k + 2) + div_frame(k, int64_t(c.d_room) + 2, p.threads);
            comp_frame = sbn4::algo::max(comp_frame, rooms + sbn4::algo::max(c.frame_bytes, div));
            stack = sbn4::algo::max(stack, c.worker_stack_bytes);
        }
        p.room[1] = etop + 2 - g;   // a sum: its top and a carry above the components' grid
        p.limbs = p.room[1] + 1;
        frame = (f.n == 1 ? 0 : 2 * take_bytes(p.room[1])) + comp_frame;   // one component: no sums (execute)
    } else {
        // pi = C R rsqrt(R) D / N: the series, rsqrt, the division q = D / N and r = q y each 2^(leps - 2), weighted by
        // their effect on the value v (v / S, v sqrt(R), v S = C sqrt(R), C R)
        const double lv = f.log2_value, lr = 0.5 * std::log2(double(f.root)), lc = std::log2(double(f.scale));
        const double bits = double(-leps) + 2 + 2 * lv - (lc + lr);
        // y and q two limbs past r's grid besides: r = q y is then the high product (k limbs at its grid L2)
        p.op_leps[2] = leps - 2 - int64_t(std::ceil(lc + 2 * lr));                                // r (C R)
        p.op_leps[0] = sbn4::algo::min(leps - 2 - int64_t(std::ceil(lv + lr)), p.op_leps[2] - 128);    // rsqrt
        p.op_leps[1] = sbn4::algo::min(leps - 2 - int64_t(std::ceil(lc + lr)), p.op_leps[2] - 128);    // q
        series_facts F{};
        if (const status s = series_analyze(f.term[0], F); !s.ok()) return s;
        if (const status s = series_query(F, bits, sl, sw, p.comp[0]); !s.ok()) return s;
        const series_plan &c = p.comp[0];
        const limb rl = limb(f.root);
        const fx x{&rl, 1, 1};
        const int64_t ky = fp::rsqrt_need(x, p.op_leps[0]);
        const int64_t kq = 1 - grid_of(p.op_leps[1]);   // q = D / N < 1
        const fx qd{nullptr, 1, uint64_t(kq)}, yd{nullptr, 0, uint64_t(ky)};
        const fp::mulshape ms = fp::mul_shape(qd, yd, p.op_leps[2]);
        const int64_t kr = ms.k <= 0 ? 1 : ms.full ? ms.ka + ms.kb : ms.k;
        p.room[0] = ky + 1, p.room[1] = kq + 2, p.room[2] = kr + 2;
        p.limbs = sbn4::algo::max(p.room[1], p.room[2] + 1);
        const uint64_t rooms = take_bytes(int64_t(c.n_room) + 3) + take_bytes(int64_t(c.d_room) + 3);
        const uint64_t series_part = rooms + sbn4::algo::max(c.frame_bytes, div_frame(kq, int64_t(c.n_room) + 2, p.threads));
        frame = take_bytes(p.room[0]) + sbn4::algo::max({rsqrt_frame(ky, p.threads), series_part,
                                                  take_bytes(p.room[2]) + mul_frame(ms, p.threads)});
        stack = c.worker_stack_bytes;
    }
    p.frame_bytes = frame + 128, p.worker_stack_bytes = stack;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    return ok_status();
}

fxr constant_execute(const constant_plan &p, const exec &e, limb *z) noexcept {
    SBN4_EXECUTION_SCOPE();
    if (p.kind == terminal::gamma) return gamma_execute(p, e, z);
    if (p.kind == terminal::table) {   // the fraction limbs from the grid up, then the units limb (c >= 1)
        const gen::constant_table &t = *table_of(p.id);
        const int64_t g = p.op_leps[0], L = gen::constant_table_limbs;
        std::memcpy(z, t.frac + (L + g), size_t(-g) * 8);
        int64_t n = -g;
        if (t.units) z[n++] = t.units;
        return fxr{g + n, uint64_t(n)};
    }
    frame_scope scope(e.stack);
    auto take = [&](int64_t limbs) { return e.stack.take<limb>(size_t(limbs)); };
    if (p.kind == terminal::ratio && p.n == 1) {
        // one component: the quotient straight into z (its room: p.limbs >= room[0]) and the offset added there, an
        // exact sum on its own grid (fp::add's result: the same limbs), without the two copies of the general path
        // (2026-11-03: 0.04 s of e's 2.85 s at 10^9 digits on 16 ranks)
        const series_plan &c = p.comp[0];
        value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
        series_execute(c, e, N, D);
        times(N, p.coeff[0]);
        times(D, int64_t(p.divisor));
        N.e2 += binary_scale(c);
        const fx a = as_fx(N), b = as_fx(D);
        fxr qr{};
        const status st = fp::div(e, qr, z, a, b, p.op_leps[0]);
        SBN4_INVARIANT(st.ok() && fp::len(qr.ns) <= p.room[0], "constant: a division within its quote");
        if (!p.offset) return qr;
        const int64_t n = fp::len(qr.ns), unit = n - qr.e;   // z[unit]: the limb of weight 1
        if (!(qr.ns & fp::sign_bit) && p.offset > 0 && unit >= 0 && unit < n) {
            if (core::add_1(z + unit, size_t(n - unit), limb(p.offset))) {
                z[n] = 1;
                return fxr{qr.e + 1, uint64_t(n + 1)};
            }
            return qr;
        }
        const limb o = limb(p.offset < 0 ? -p.offset : p.offset);
        const fx ov{&o, 1, 1 | (p.offset < 0 ? fp::sign_bit : 0)};
        limb *q = take(n);
        std::memcpy(q, z, size_t(n) * 8);
        return core::fp::add(z, fx{q, qr.e, qr.ns}, ov, p.op_leps[0] - 256);
    }
    if (p.kind == terminal::ratio) {
        limb *acc[2] = {take(p.room[1]), take(p.room[1])};
        fx sum{acc[0], 0, 0};
        unsigned cur = 0;
        const int64_t add_leps = p.op_leps[0] - 256;   // the sums exact (no limb dropped above the grids)
        for (unsigned i = 0; i < p.n; ++i) {
            const auto mk = e.stack.save();
            const series_plan &c = p.comp[i];
            value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
            series_execute(c, e, N, D);
            times(N, p.coeff[i]);   // c_i S_i / divisor = 2^scale c_i N / (divisor D)
            times(D, int64_t(p.divisor));
            N.e2 += binary_scale(c);
            const fx a = as_fx(N), b = as_fx(D);
            limb *q = take(p.room[0]);
            fxr qr{};
            const status st = fp::div(e, qr, q, a, b, p.op_leps[0]);
            SBN4_INVARIANT(st.ok() && fp::len(qr.ns) <= p.room[0], "constant: a division within its quote");
            const fx qv{q, qr.e, qr.ns};
            if (!i) {
                std::memcpy(acc[cur], q, size_t(fp::len(qr.ns)) * 8);
                sum = fx{acc[cur], qr.e, qr.ns};
            } else {
                const fxr s = core::fp::add(acc[cur ^ 1], sum, qv, add_leps);
                SBN4_INVARIANT(fp::len(s.ns) <= p.room[1], "constant: a sum within its room");
                cur ^= 1, sum = fx{acc[cur], s.e, s.ns};
            }
            e.stack.rewind(mk);
        }
        if (p.offset) {
            const limb o = limb(p.offset < 0 ? -p.offset : p.offset);
            const fx ov{&o, 1, 1 | (p.offset < 0 ? fp::sign_bit : 0)};
            return core::fp::add(z, sum, ov, add_leps);
        }
        std::memcpy(z, sum.d, size_t(fp::len(sum.ns)) * 8);
        return fxr{sum.e, sum.ns};
    }
    // pi: y = rsqrt(R), q = D / N into z, r = q y, z = C R r
    const limb rl = limb(p.root);
    const fx x{&rl, 1, 1};
    limb *y = take(p.room[0]);
    fxr yr{};
    SBN4_INVARIANT(fp::rsqrt(e, yr, y, x, p.op_leps[0]).ok(), "constant: rsqrt within its quote");
    fxr qr{};
    {
        const auto mk = e.stack.save();
        const series_plan &c = p.comp[0];
        value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
        series_execute(c, e, N, D);
        const fx a = as_fx(D), b = as_fx(N);
        SBN4_INVARIANT(fp::div(e, qr, z, a, b, p.op_leps[1]).ok() && fp::len(qr.ns) <= p.room[1],
                       "constant: the division within its quote");
        e.stack.rewind(mk);
    }
    limb *r = take(p.room[2]);
    fxr rr{};
    SBN4_INVARIANT(fp::mul(e, rr, r, fx{z, qr.e, qr.ns}, fx{y, yr.e, yr.ns}, p.op_leps[2]).ok() &&
                       fp::len(rr.ns) <= p.room[2],
                   "constant: the product within its quote");
    int64_t n = fp::len(rr.ns), ez = rr.e;
    const limb carry = core::mul_1(z, r, size_t(n), limb(p.scale * p.root));
    if (carry) z[n++] = carry, ++ez;
    return fxr{ez, uint64_t(n) | (rr.ns & fp::sign_bit)};
}

// ---------------------------------------------------------------------------------------------- decimal digits

namespace {
constexpr int64_t digits_guard_bits = 66;
// the enclosure's format shape for the plan (the grid's exponent g, the cut j above it), M zero-extended to a fixed top
plan::format_shape digits_shape(const digits_plan &d, int64_t g, int64_t j, int64_t top) noexcept {
    plan::format_shape s;
    s.base = 10, s.exponent = 64 * g + j, s.fraction_digits = d.digits, s.mode = plan::radix_mode::enclosed;
    s.limbs = uint64_t(sbn4::algo::max<int64_t>((64 * top - s.exponent + 63) / 64, 1));
    return s;
}
int64_t result_grid(const constant_plan &p) noexcept {
    // gamma's last operation: s1 - ln n (opposite signs, both below its grid): the add's L = floor(leps / 64)
    if (p.kind == terminal::gamma) return p.op_leps[0] >> 6;
    if (p.kind == terminal::table) return p.op_leps[0];
    return grid_of(p.kind == terminal::root_ratio ? p.op_leps[2] : p.op_leps[0]);
}
int64_t result_top(const constant_plan &p) noexcept {   // z's limb exponent at most
    return int64_t(std::floor(p.log2_value / 64)) + 2;
}
constexpr uint8_t ascii_digits[64] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
// The value Z (n limbs in z, zeros above them) lies in (Z - E, Z + E) units 2^(64 g), E = 2^t: z = lo = Z - E, and the
// cut j: the cell of 2^j above lo holding lo + 2E - 1 (the digits format M = lo >> j)
int64_t enclosure_cut(limb *z, uint64_t n, int64_t t) noexcept {
    core::sub_1(z + t / 64, n - uint64_t(t / 64), limb(1) << (t % 64));
    bool low_zero = true;   // lo mod 2^(t + 1) = 0
    for (int64_t b = 0; b <= t && low_zero; ++b) low_zero = !(z[b / 64] >> (b % 64) & 1);
    if (low_zero) return t + 1;
    int64_t b = t + 1;   // the carry runs through the ones from bit t + 1: past the first zero
    while (z[b / 64] >> (b % 64) & 1) ++b;
    return b + 1;
}
}  // namespace

status digits_layout(digits_plan &d, const series_limits &lim) noexcept;

status constant_digits_query(constant_id id, uint64_t digits, const series_limits &lim, const series_switches &sw,
                             digits_plan &d) noexcept {
    if (unsigned(id) >= constant_count) {
        d.digits = 0, d.layout = {}, d.frame_bytes = 0, d.fmt_on = 0, d.fmt_cut = 0;
        reset_head(d.value);
        return unsupported(constant_limit_id);
    }
    {
        const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - digits_guard_bits;
        series_limits vl = lim;
        vl.memory_bytes = 0;
        if (table_query(id, leps, vl, sw, d.value)) {
            SBN4_COUNT_QUERY(digits);
            SBN4_COUNT_QUERY(constant);
            d.layout = {}, d.frame_bytes = 0, d.digits = digits, d.fmt_on = 0;
            return digits_layout(d, lim);
        }
    }
    if (id == constant_id::gamma) {
        SBN4_COUNT_QUERY(digits);
        d.layout = {}, d.frame_bytes = 0, d.fmt_on = 0;   // (the value's plan: gamma_query resets its head)
        d.digits = digits;
        const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - digits_guard_bits;
        series_limits vl = lim;
        vl.memory_bytes = 0;
        if (const status s = gamma_query(leps, vl, sw, d.value); !s.ok()) return s;
        return digits_layout(d, lim);
    }
    constant_formula f;   // (its header and first n terms: formula_of)
    formula_of(id, f);
    const status s = constant_digits_query(f, digits, lim, sw, d);
    d.value.id = id;
    return s;
}

status constant_digits_query(const constant_formula &f, uint64_t digits, const series_limits &lim,
                             const series_switches &sw, digits_plan &d) noexcept {
    SBN4_COUNT_QUERY(digits);
    d.layout = {}, d.frame_bytes = 0, d.fmt_on = 0;   // (the value's plan: constant_query resets its head)
    d.digits = digits;
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - digits_guard_bits;
    series_limits vl = lim;
    vl.memory_bytes = 0;
    if (const status s = constant_query(f, leps, vl, sw, d.value); !s.ok()) return s;
    return digits_layout(d, lim);
}

status digits_layout(digits_plan &d, const series_limits &lim) noexcept {
    const int64_t leps = d.value.leps;
    const int64_t g = result_grid(d.value), top = result_top(d.value), t = sbn4::algo::max<int64_t>(0, leps - 64 * g);
    d.layout = plan::format_layout_of(digits_shape(d, g, t + 1, top));
    d.fmt_on = 0, d.fmt_cut = 0;
    if (d.value.kind == terminal::table) {   // the value known now: its cut and that one shape's plan (the run's)
        limb z[gen::constant_table_limbs + 8] = {};
        const gen::constant_table &tb = *table_of(d.value.id);
        const int64_t L = gen::constant_table_limbs, n = -g + (tb.units ? 1 : 0);
        std::memcpy(z, tb.frac + (L + g), size_t(-g) * 8);
        if (tb.units) z[-g] = tb.units;
        const int64_t j = enclosure_cut(z, uint64_t(n), t);
        if (const status s = plan::format_query(digits_shape(d, g, j, top), ascii_digits, plan::mul_limits{0, d.value.threads}, d.fmt);
            !s.ok())
            return s;
        d.fmt_on = 1, d.fmt_cut = j;
        const int64_t mlimbs = sbn4::algo::max<int64_t>(d.value.limbs, int64_t(digits_shape(d, g, t + 1, top).limbs)) + 2;
        d.frame_bytes = take_bytes(mlimbs) + sbn4::algo::max(d.value.frame_bytes, d.fmt.frame_bytes) + 128;
        if (lim.memory_bytes && d.frame_bytes > lim.memory_bytes) return insufficient(d.frame_bytes, lim.memory_bytes);
        return ok_status();
    }
    uint64_t fmt = 0;
    for (int64_t j : {t + 1, t + 2, t + 8, t + 64, t + 128}) {
        plan::format_plan fp_{};
        if (plan::format_query(digits_shape(d, g, j, top), ascii_digits, plan::mul_limits{0, d.value.threads}, fp_).ok())
            fmt = sbn4::algo::max(fmt, fp_.frame_bytes);
    }
    const int64_t mlimbs = sbn4::algo::max<int64_t>(d.value.limbs, int64_t(digits_shape(d, g, t + 1, top).limbs)) + 2;
    d.frame_bytes = take_bytes(mlimbs) + sbn4::algo::max(d.value.frame_bytes, fmt) + 128;
    if (lim.memory_bytes && d.frame_bytes > lim.memory_bytes) return insufficient(d.frame_bytes, lim.memory_bytes);
    return ok_status();
}

plan::format_result constant_digits(const digits_plan &d, const exec &e, uint8_t *out) noexcept {
    frame_scope scope(e.stack);
    const int64_t g = result_grid(d.value), top = result_top(d.value);
    const int64_t mlimbs = sbn4::algo::max<int64_t>(d.value.limbs, int64_t(digits_shape(d, g, 1, top).limbs)) + 2;
    limb *z = e.stack.take<limb>(size_t(mlimbs));
    std::memset(z, 0, size_t(mlimbs) * 8);
    const fxr r = constant_execute(d.value, e, z);
    SBN4_INVARIANT(!(r.ns & fp::sign_bit) && r.e - fp::len(r.ns) == g, "constant: a positive value on its grid");
    const int64_t t = sbn4::algo::max<int64_t>(0, d.value.leps - 64 * g);
    const uint64_t n = uint64_t(fp::len(r.ns));
    const int64_t j = enclosure_cut(z, n, t);
    // M = lo >> j, in place
    const uint64_t w = uint64_t(j / 64), s = uint64_t(j % 64), mn = n > w ? n - w : 0;
    for (uint64_t i = 0; i < mn; ++i)
        z[i] = s ? (z[i + w] >> s) | (i + w + 1 < n ? z[i + w + 1] << (64 - s) : 0) : z[i + w];
    for (uint64_t i = mn; i < uint64_t(mlimbs); ++i) z[i] = 0;
    if (d.fmt_on && j == d.fmt_cut) return plan::format_execute(d.fmt, e, out, z);   // (a table's: its query's plan)
    const plan::format_shape shape = digits_shape(d, g, j, top);
    plan::format_result res{};
    const status st = plan::format_dyadic(e, out, res, z, shape, ascii_digits);
    SBN4_INVARIANT(st.ok(), "constant: the digits within their quote");
    return res;
}

}  // namespace sbn4::series
